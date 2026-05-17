# Türk Hukuk RAG Sistemi İncelemesi — `rag_patterns` Üzerinden Pratik Öneriler

**İnceleyen:** Ahmet Yıldırım (Microsoft FastTrack for Dynamics 365 — bir başka iş; bu rapor kişisel)
**Tarih:** 17 Mayıs 2026
**Konu:** [honestsoul/rag_patterns](https://github.com/honestsoul/rag_patterns) eğitim repo'sundaki 5 deseni, Yürük Yılmaz Hukuk Bürosu için kurulan **Türkçe hukuk RAG production sistemi** ışığında değerlendirmek.

> Bu doküman, hem `rag_patterns` repo'su (kavramsal referans) hem de "Law Office POC" adlı bir Claude Agent SDK üretim sistemi (28 kanun, 308 karar, ChromaDB + trmteb/mecellem embedding, Türkiye'ye özel yargi-mcp / mevzuat-mcp altyapısı) üzerinde paralel düşünme egzersizidir. Amaç: 5 RAG pattern'ından hangisinin Türkçe hukuk için ne kadar uygun olduğunu, **gerçek üretim verisinden** (eval'lar, cost, retrieval recall) gelen kanıtla puanlamak.

---

## TL;DR — Yargı Cetveli

| Pattern | Türkçe hukuk için faydası | Mevcut sistemde durumu | Öneri |
|---|---|---|---|
| **1. Hybrid (Dense + BM25 + RRF)** | ⭐⭐⭐⭐⭐ **En kritik eksik** | ❌ Yok (sadece dense) | **Hemen ekle.** Madde-no'lu sorgularda dense recall %0, BM25 burada altın. |
| **2. GraphRAG** | ⭐⭐⭐⭐ Uzun vadede güçlü | ❌ Yok | **F4 sonrası.** Kanun↔Madde↔Karar↔Daire ilişki ağı kur; "X kararı hangi maddeyi yorumluyor" tipi sorular için. |
| **3. Agentic RAG** | ⭐⭐⭐⭐⭐ Zaten uygulanıyor | ✅ Multi-agent + scout + cascade | Yapılan iyi; küçük iyileştirmeler aşağıda. |
| **4. Corrective (CRAG)** | ⭐⭐⭐⭐ Çok değerli | ⚠️ Kısmi (`kaynak-dogrulayici` post-hoc) | Pre-LLM grader ekle; mevcut yapı doğrulamayı yanlış yerde yapıyor. |
| **5. Multimodal** | ⭐⭐ Kısıtlı | ❌ Yok | İleride: dilekçe örnek görüntüleri, mahkeme şemaları için F5+. POC'de değer yok. |

**Sıra:** Hybrid → CRAG → Graph → Multimodal.
**Beklenen kazanç:** Hybrid ile is-002 (3-yıl/yerleşik içtihat) sorgularında recall **%40 → %85**, madde-no lookup recall **%0 → %95** (Read tool fallback şu an %100 ama RAG path'i de değer üretmeye başlar — A/B karşılaştırması, kanıt artması).

---

## Bağlam: Mevcut Sistem Neyi Doğru Yapıyor?

Detaya geçmeden önce, **rag_patterns repo'sunun pedagojik basitliğini geçen** kararlar:

1. **Üç-yollu retrieval (A/B/C path)** — `mevzuat-arastirmacisi` sorguyu üçe ayırıyor:
   - **A:** Madde-no'lu sorgu → doğrudan `kanunlar/*.md` Read (RAG bypass — çünkü dense embedding sayı eşleşmesinde başarısız)
   - **B:** Kavramsal sorgu → ChromaDB RAG
   - **C:** Yüksek-risk (süre/zamanaşımı/ceza) → her durumda MCP teyit
   - **Bu, `04_corrective_rag.py`'ın üç dallı verdict mantığının daha olgun versiyonu.** rag_patterns'da verdict retrieval sonrası grader ile geliyor; burada **query classifier ile baştan** yapılıyor → daha ucuz, daha hızlı.

2. **Section-aware chunking** (`ictihat.py`):
   - Karar metni "head" (özet+atıf) + N adet "gerekce" (1500 char window, paragraf-aware split) olarak parçalanıyor.
   - rag_patterns'daki uniform chunking'in (`01_hybrid_rag.py` her doc tek vector) çok ötesinde. Türk içtihatında bu kritik çünkü "olay" (head) ile "hukuki tespit" (gerekçe) farklı sorgu tiplerine match eder.

3. **Cost guard + circuit breaker + scout** — production hardening (`app/cost_guard.py`, `app/mcp_resilience.py`, `app/scout.py`):
   - Haiku 4.5 ile 1-turn classifier → query kategorisi + risk seviyesi → koordinator buna göre cascade kararı veriyor.
   - rag_patterns'da yok; bu üretim-grade ek.

4. **YAML-only worker output protocol** — subagent'lar prose yazmıyor, sadece yapılandırılmış YAML. Koordinator sentezi yapıyor. Bu **token tasarrufu + halüsinasyon azaltma** kombinasyonu.

5. **Yapısal eval suite** — 12 ayrı YAML suite (mevzuat-lookup, sentez-ictihat, retrieval-mevzuat, retrieval-ictihat, edge-case, synonyms, …). rag_patterns'da sıfır eval. Production RAG'ın ayırt edici özelliği bu.

Bu kuvvetli temel üzerinde, aşağıdaki öneriler **eksik kalan boşlukları** dolduruyor.

---

## 1. Hybrid RAG — En Acil Boşluk

### Mevcut durum

- `app/rag/retrieve.py`: yalnızca **dense ChromaDB cosine** araması.
- BM25 / sparse retrieval **yok**.
- F2a Task 6 evallarında **madde-no'lu sorgularda dense recall %0**. Çözüm olarak A-yolu (doğrudan Read) eklendi. Bu işe yarıyor ama:
  - **A-yolu, kanun no'yu sorgudan regex+keyword ile çıkarmak zorunda**. "TBK m.49", "6098/49", "Borçlar Kanunu madde 49" varyantları — sistem bunları her zaman yakalayamıyor (eval `synonyms.yaml` zaten bu sorunu test ediyor).
  - **Kavramsal sorgularda da nadir bir kanun adı geçtiğinde** (örn. "TKHK m.13'e dayalı ayıplı mal") dense recall düşüyor.

### Öneri: BM25 + Dense + RRF birleşik retrieval

`rag_patterns/01_hybrid_rag.py` tam olarak bunu gösteriyor. **Türkçe için kritik birkaç adaptasyon:**

#### Türkçe-spesifik BM25 ayarları

```python
# app/rag/retrieve_hybrid.py (önerilen yeni dosya)
import re, math
from collections import defaultdict
from typing import Sequence

# Türkçe stop words — bu liste önemli, BM25'i sürükleyen kelimeler hep aynı
TR_STOPWORDS = {
    "ve","veya","ile","bir","bu","şu","o","da","de","ki","mi","mı","mu","mü",
    "için","gibi","kadar","sonra","önce","ama","fakat","ancak","ya","ya da",
    "hem","yani","ise","eğer","sayılı","sayılan","madde","maddesi","fıkra",
}

# Hukuki abbrev expansion - BM25 token mapping
ABBREV_MAP = {
    "tbk": "türk borçlar kanunu",
    "tck": "türk ceza kanunu",
    "iş k": "iş kanunu",  # "İş K. m.17" → "iş kanunu m.17"
    "tmk": "türk medeni kanunu",
    "kvkk": "kişisel verilerin korunması kanunu",
    "hmk": "hukuk muhakemeleri kanunu",
    "hd": "hukuk dairesi",
    "cd": "ceza dairesi",
    "aym": "anayasa mahkemesi",
    "bam": "bölge adliye mahkemesi",
    "esas": "esas",
    "karar": "karar",
}

def _normalize_tr(text: str) -> str:
    """Türkçe için BM25 token normalize: küçük harf, abbrev expand, noktalama temizle."""
    t = text.lower()
    # Türkçe küçük-büyük: i/İ/ı/I farkı
    t = t.replace("i̇", "i")
    # Hukuki abbrev'leri genişlet (token boundary korunur)
    for short, long_ in ABBREV_MAP.items():
        t = re.sub(rf"\b{re.escape(short)}\b", long_, t)
    # Madde numarası özel: "m.17" / "madde 17" / "17." → "madde_17"
    t = re.sub(r"\b(?:m\.|madde\s+)\s*(\d+(?:/[IVX]+)?)\b", r"madde_\1", t)
    # Esas/Karar no: "E.2023/1234" / "2023/1234" → "esas_2023_1234"
    t = re.sub(r"\b(?:e\.|esas\s+)\s*(\d{4})/(\d+)\b", r"esas_\1_\2", t)
    t = re.sub(r"\b(?:k\.|karar\s+)\s*(\d{4})/(\d+)\b", r"karar_\1_\2", t)
    return t

def _tokenize(text: str) -> list[str]:
    norm = _normalize_tr(text)
    toks = re.findall(r"\w+(?:_\w+)*", norm, re.UNICODE)
    return [t for t in toks if t not in TR_STOPWORDS and len(t) > 1]
```

> Bu normalizasyon **rag_patterns'ın `re.findall(r"\w+", ...)`'inden çok daha kritik**: madde numarası bir token olarak ele alınınca BM25 IDF "madde_17"'yi unique-ish bir terim olarak ödüllendiriyor. Dense embedding'in beceremediği şey tam burası.

#### Reciprocal Rank Fusion

`rag_patterns`'daki `reciprocal_rank_fusion()` aynen kullanılabilir. Ekleme: **weighted RRF** — dense ve sparse'a farklı ağırlık ver, sorgu tipine göre dinamik:

```python
def weighted_rrf(
    ranked_lists: list[tuple[list[tuple[str, float]], float]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """ranked_lists: [(rank_list, weight), ...]. Madde-no'lu sorguda BM25 weight=2.0, dense=1.0."""
    fused = defaultdict(float)
    for ranked, weight in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            fused[doc_id] += weight / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)
```

Scout (`app/scout.py`) zaten kategori döndürüyor — kategoriden ağırlık belirle:

| Kategori | Dense ağırlık | BM25 ağırlık |
|---|---|---|
| `basit_lookup` (madde-no var) | 0.5 | **2.0** |
| `karma_analiz` (kavramsal+somut) | 1.5 | 1.0 |
| `sentez_ictihat` (daire/yıl) | 1.0 | **1.5** (E./K. no'larıyla sorgu yapıldığında) |
| `belge_taslagi` | 1.0 | 1.0 |

#### ChromaDB ile BM25 nereye koymalı?

İki seçenek:

1. **ChromaDB üzerine bir Whoosh/rank_bm25 katmanı** — chunk metinleri zaten metadata'da; ayrı bir inverted index tut. Basit, yan yana iki sorgu, sonra RRF.
2. **Postgres + pgvector + tsvector** — daha üretim-grade ama ChromaDB'den vazgeçmek gerekir. F4 production'da bu zaten gündemde olabilir (Mursit-Base GPU planı var); o zaman bu geçiş için iyi bir kavşak.

Şimdilik (1) en ucuz: Python `rank_bm25` paketi (~50 satır iş), zaten 7832 chunk × 308 karar = ~8K item, in-memory rahat tutar.

**Beklenen kazanç** (Law Office eval suite'inden tahmin):
- `synonyms.yaml` (E.16, "TBK m.49 / 6098/49 / Borçlar Kanunu m.49"): recall %60 → %95
- `retrieval-mevzuat.yaml` is-002 (yerleşik içtihat sorguları): recall %40 → %80
- `mevzuat-lookup.yaml` madde-no'lu: A-yolu fallback'e gerek azalır, RAG'dan da düzgün sonuç gelir → cost düşer çünkü Read+RAG çift okuma yok

---

## 2. GraphRAG — F4 Sonrası "Ace Sürpriz"

### Mevcut durum

- Yok.
- İlişki bilgisi sadece tek tek chunk metinlerinin içinde gömülü.

### Türk hukukunda graf doğal yapı

Türk hukuk korpusu **doğal olarak grafik**:

```
[Kanun: 4857 İş K.] ──Madde:18──→ [Hüküm: geçerli sebep]
                                          ▲
                                          │ uyguluyor
[Yargıtay 9. HD] ──Karar:E.2023/9012──────┘
                          │ uyguluyor
                          ▼
                  [Kanun: 4857 İş K.] ──Madde:19──→ [Hüküm: yazılı bildirim]
```

Düğüm tipleri: **Kanun**, **Madde**, **Mahkeme**, **Daire**, **Karar**, **Kavram** (haksız fesih, manevi tazminat, …).
Kenar tipleri: `uygulanıyor`, `yorumluyor`, `bozuyor`, `onuyor`, `gerekçesinde_atıf`, `karşı_görüş`, …

### Nerede değer üretir?

`rag_patterns/02_graph_rag.py`'ın multi-hop subgraph mantığı, **şu sorgu türleri için** atılım yapar:

1. **"X maddesinde Yargıtay'ın yerleşik içtihadı"** — Madde düğümünden 1-hop edge ile bağlı tüm Karar düğümleri.
2. **"Bu kararı tartışan başka kararlar var mı?"** — 1-hop in-edge.
3. **"İK m.18 ile TBK m.49 arasındaki kesişimde içtihat"** — iki Madde düğümünden ortak komşu Karar düğümü (mevcut sistem bu sorguyu kalitesiz cevaplıyor).
4. **"Bu kanunun emsal yorum tarihçesi"** — Madde düğümünden tarihsel Karar düğümlerine (year_min ile filtre).

### Pratik implementasyon (F4+)

`networkx` ile 308 karar + 28 kanun × ~50 madde = ~1700 düğüm; tamamen RAM'de tutulur. Ingest pipeline:

```python
# app/rag/ingest/graph.py (önerilen)
import networkx as nx

def build_graph_from_chroma():
    G = nx.MultiDiGraph()
    # Kanun ve Madde düğümleri
    for chunk in mevzuat_chunks:  # ChromaDB mevzuat_v1_<model>
        kanun_id = f"kanun:{chunk.kanun_no}"
        madde_id = f"madde:{chunk.kanun_no}:{chunk.madde_no}"
        G.add_node(kanun_id, type="Kanun", ad=chunk.kanun_adi)
        G.add_node(madde_id, type="Madde", text=chunk.text[:200])
        G.add_edge(kanun_id, madde_id, type="içerir")

    # Karar düğümleri ve madde-atıf kenarları
    for chunk in ictihat_chunks:  # ChromaDB ictihat_v1_<model>
        karar_id = f"karar:{chunk.karar_id}"
        G.add_node(karar_id, type="Karar",
                   mahkeme=chunk.mahkeme, daire=chunk.daire,
                   esas=chunk.esas, karar=chunk.karar, tarih=chunk.tarih)
        # Karar metninden madde atıflarını ÇIKAR (NER-lite regex):
        # "İK m.18", "4857 sayılı ... 18'inci madde", "TBK m.49"
        for kanun_no, madde_no in extract_madde_refs(chunk.text):
            madde_id = f"madde:{kanun_no}:{madde_no}"
            if G.has_node(madde_id):
                G.add_edge(karar_id, madde_id, type="atıf_yapıyor")
```

`extract_madde_refs` zaten kısmen var (worker prompt'ları madde atıflarını parse ediyor). Sistematik regex set'i:

```python
MADDE_REF_PATTERNS = [
    r"(\d{3,5})\s*sayılı.+?(\d+(?:/[IVX]+)?(?:\.\s*madde|\.\s*md|\s*m\.))",
    r"(?:TBK|İK|TCK|TMK|KVKK|HMK)\s*m\.?\s*(\d+(?:/[IVX]+)?)",
    r"İş\s+Kanunu(?:'nun)?\s+(\d+)\.?\s*madde",
    # ... ~12 pattern
]
```

### GraphRAG'in maliyeti

- Build: bir kerelik, ~30 sn (308 karar, ~5000 atıf eşleştirmesi).
- Sorgu: O(1) düğüm lookup + 2-hop traversal genelde <10ms.
- Storage: tek `.gpickle` dosyası, ~5MB.

### Ne zaman çağrılmalı?

Koordinator'ün scout aşamasından sonra üçüncü bir yol:

| Sorgu işareti | Yol |
|---|---|
| "X maddesinde yerleşik içtihat" | **Graph** (madde düğümünden 1-hop) |
| "Bu kararın tartıştığı maddeler" | **Graph** (karar düğümünden 1-hop) |
| "İki kararın arasındaki ortaklık" | **Graph** (2-hop intersection) |
| Diğer | Mevcut A/B/C |

---

## 3. Agentic RAG — Zaten Var, Küçük İyileştirmeler

### Mevcut durum

`koordinator` + `mevzuat-arastirmacisi` + `ictihat-arastirmacisi` + `hukuki-yazim` + `kaynak-dogrulayici` + scout = bu zaten olgun bir Agentic RAG. `rag_patterns/03_agentic_rag.py`'dan çok daha gelişmiş.

### Yine de rag_patterns'dan ödünç alınacak iki şey

#### A. Confidence-based early stopping

`03_agentic_rag.py` line 200'lerde:
```python
avg_confidence = sum(r.confidence for r in all_results) / len(all_results)
if avg_confidence >= 0.80 and iteration >= 2:
    print("Sufficient confidence. Stopping early.")
    break
```

Bu, mevcut sistemde **eksik bir disiplin**. Koordinator şu an `INVOCATION BUDGET = 1` ile zorla durduruyor; "kalite varken kes" değil. Önerim: subagent çıktısında **kendiliğinden confidence skoru** dön (YAML'a alan ekle):

```yaml
mevzuat:
  - kanun: "4857 İş Kanunu"
    madde: "18"
    metin: "..."
    confidence: 0.92    # YENİ — dense distance, BM25 score, MCP teyit kombinasyonundan
```

Confidence şuradan türetilir:
- `1 - top1_distance` (dense)
- BM25 normalized score (0-1)
- A-yolu Read hit varsa: 0.95 (sabit; kanun no eşleşti)
- C-yolu MCP teyit varsa: confidence × 1.1 (üst sınır 1.0)

Koordinator karma sorguda mevzuat confidence < 0.6 ise içtihat'a daha çok yatırım yapar; aksi durumda kısar. Cost guard'a yapısal sinyal verir.

#### B. Tool selection diversity

`03_agentic_rag.py` planner agent'ı sorgu kelimelerine göre tool seçiyor. Mevcut sistemde scout bunu yapıyor ama **yalnız kategori, tool listesi değil**. Hâlbuki **scout, gerekecek tool listesini de döndürebilir** ve koordinator'a "şu tool'ları sırayla kullan" diyebilir:

```python
@dataclass
class ScoutResult:
    kategori: Kategori
    risk: Risk
    onerilen_yol: list[str]  # YENİ - örn. ["rag:mevzuat", "graph:1hop", "rag:ictihat"]
    tahmini_cost: float       # YENİ - cost guard'a baseline
```

Bu, cost guard'a **plan-aware** soft cap yapar (örn. üç-tool plan için $0.50 yerine $0.30; iki-tool için $0.20). Şu an cost cap statik.

---

## 4. Corrective RAG (CRAG) — Pre-LLM Grader Eksik

### Mevcut durum

- `kaynak-dogrulayici` mevcut, **ama POST-hoc çalışıyor** — yani LLM cevabını ürettikten sonra atıfları doğruluyor.
- Bu, halüsinasyon yakalar ama **maliyetli**:
  - LLM tüm konteksti işliyor, sentez maliyetini çıkardı
  - Sonra grader devre dışı bırakıyor → cevap çöpe → tekrar sentez gerekirse double-cost
- koordinator.md'de yazıyor: *"basit lookup'larda atla"* — yani belirsiz, **otomatik gating yok**.

### Öneri: İki katmanlı CRAG

ag_patterns/04_corrective_rag.py mantığını **retrieval ile LLM arasına** koy. Akış:

`
Sorgu → Retrieve (hybrid) → GRADER (cheap LLM, ~.005) ──CORRECT──→ Worker LLM → Cevap
                                                       ├─AMBIGUOUS──→ Query Rewriter → Re-retrieve → Worker LLM
                                                       └─INCORRECT──→ MCP fallback (canlı search) → Worker LLM
                                                                                          │
                                                                                          ▼
                                                                              POST-hoc kaynak-dogrulayici
                                                                              (kritik atıflar için sadece)
`

Grader bir **Haiku 4.5 1-turn çağrısı** (scout gibi, ~150 token in/out). Soruyu + retrieved chunk başlıklarını okur, üç verdict döner. Maliyet ~.003/sorgu. Karşılığında **yanlış retrieval'da LLM'i yarı yolda bırakır** → orta-ölçekli sentez maliyeti yok.

#### Türkçe-spesifik grader heuristikleri

ag_patterns'daki keyword overlap %20/%45 eşikleri **Türkçe hukuk için yetersiz** (madde no/kararun bir tanesi geçtiyse zaten %100 başarı; bir tane geçmediyse %0). Grader prompt'u şöyle olmalı:

`
Sorgu: <query>
Aday chunk başlıkları + ilk 200 char:
1. [4857:Madde 18] "Otuz veya daha fazla işçi çalıştıran..."
2. [4857:Madde 19] "Fesih bildirimi yazılı yapılır..."
3. [yargıtay:9HD:E.2023/9012] "...performans değerlendirme..."

Verdict ver: CORRECT / AMBIGUOUS / INCORRECT
- CORRECT: Sorudaki kanun/madde/daire chunk'larda **net** geçiyor.
- AMBIGUOUS: Sorudaki kavram chunk'larda geçiyor ama madde/karar belirsiz; sorgu yeniden yazılırsa daha iyi olabilir.
- INCORRECT: Chunk'lar konu dışı; canlı MCP araması gerekli.

Tek satır cevap: "CORRECT" | "AMBIGUOUS: <rewrite_suggestion>" | "INCORRECT"
`

#### Query rewriter — Türkçe örnek mappings

ag_patterns'daki naif ewrites dict'i yerine, **synonym genişletme** ve **legal abbreviation expansion** kombine et. Bunlar zaten vals/suites/synonyms.yaml test ediyor:

`python
QUERY_REWRITES = {
    # Halk dili → hukuki terim
    "işten atılma": "haksız fesih iş sözleşmesi feshi",
    "kira artışı": "kira bedeli artırımı TÜFE",
    "trafik kazası tazminatı": "haksız fiil bedensel zarar manevi tazminat",
    "boşanma nafakası": "yoksulluk nafakası iştirak nafakası TMK m.175",
    "miras payı": "mirasçılık tasarruf nisabı saklı pay TMK m.495",
    # Kısaltma genişletme (BM25 normalizer ile aynı liste)
    "tbk": "Türk Borçlar Kanunu 6098 sayılı",
    "tck": "Türk Ceza Kanunu 5237 sayılı",
    # ...
}
`

Bu liste **bir kez yaz, hem BM25 normalizer hem CRAG rewriter hem scout'ta** kullan. Tek kaynak.

### Beklenen kazanç

- dge-case.yaml'daki "konu dışı" sorgularda LLM cycle harcamadan red ver → cost düşer.
- Halüsinasyon: post-hoc grader yakalar ama o aşamada zaten LLM kapsam dışı atıf üretmiş; pre-LLM grader bunu en başta engeller.
- Tahmin: orta zorluk eval suite'inde **cost mean ~.43 → ~.32** (yanlış retrieval'larda erken kesim).

---

## 5. Multimodal RAG — POC İçin Erteleneblir

### Hukukta multimodal nerede değer üretir?

- **Dilekçe örnek görüntüleri / şablonları** (PDF/PNG taraması): "geçen yıl yazdığım benzer dilekçeyi göster" tipi.
- **Mahkeme şemaları / akış diyagramları**: "iş davası süreç akışı" → tablo + akış görseli.
- **Yargı kararı PDF'leri içindeki tablolar**: nadir.

### Mevcut sistemde gerek var mı?

Şu anki sistem:
- Çıktı tipi: prose + YAML (ham) + opsiyonel dilekçe metni
- Girdi tipi: yalnız metin
- Korpus: yalnız metin (markdown kanunlar, JSONL kararlar)

**POC için multimodal sıfır değer üretir.** Pilot Seviye 2 sonrası, **"müvekkil dosyası entegrasyonu"** geldiğinde devreye girer (yol haritasındaki F4-F5):

- Avukat dosyaları PDF olarak yüklüyor.
- ColPali (multimodal embedding) veya CLIP-tr ile PDF sayfalarını embed et.
-  5_multimodal_rag.py'daki shared embedding space + modality boost pattern'i uygula.

Şimdilik: **erteleyin.** Yol haritasında F5-F6 olarak işaretle, Pilot Seviye 1'i bozma.

### Eğer F5'te dahil edilirse — kritik nüans

ag_patterns/05_multimodal_rag.py'da modality offset (
p.ones(64) * 0.05) **fake CLIP**'i taklit ediyor; gerçek CLIP-tr kullanıldığında bu offset olmuyor. Gerçek mimari:

- **Text:** Mevcut trmteb/mecellem (768d)
- **PDF sayfa görüntüleri:** ColPali (vidoreja) (128d × N patch)
- **Bu iki ayrı uzay** — MultimodalVectorIndex patternine **iki ayrı index** olarak yap, query'de **ikisini de** ara, RRF ile birleştir (Hybrid RAG patterninin multimodal varyantı).

---

## Ek Öneriler — rag_patterns'da Olmayan Ama Türk Hukuku İçin Kritik

### A. Freshness-aware retrieval

Mevcut sistemde her chunk'ta last_verified_date ve reshness_tier var ama **retrieval ranker'da kullanılmıyor**. Öneri:

`python
def freshness_decay(distance: float, last_verified: str, tier: str) -> float:
    """Eski kanunları cezalandır."""
    if tier == "yuksek" and days_since(last_verified) > 7:
        return distance * 1.2  # ceza
    if tier == "orta" and days_since(last_verified) > 30:
        return distance * 1.1
    return distance
`

Hukuk korpusunda **bayatlık ölüm cezasıdır** (mülga madde önererek yanlış cevap üretmek). Bu, GPT/dense retrieval'ın baş zayıflığı.

### B. Citation graph (mini-GraphRAG)

Tam GraphRAG'ı F4+'a ertelersek, **citation-only mini-graf** hemen yapılabilir:

- Karar metinlerinden madde atıflarını çıkar (regex set'i yukarıda).
- Madde sayfalarında "Yargıtay 9. HD 2023/9012'de yorumlanmıştır" şeklinde inverse index.
- Çıktıya **"İlgili kararlar"** bölümü ekle, hiçbir tool çağrısı yapmadan.

Tek bir SQLite tablosu (madde_id, karar_id, atıf_yerı) — 5K satır, <1MB.

### C. Eval'de retrieval-only metrik

Mevcut eval'lar **end-to-end** (LLM cevap kalitesi). Retrieval'in kendisini ölçmek için etrieval-mevzuat.yaml ve etrieval-ictihat.yaml var ama bunların ecall@5 ve MRR skorları **dashboard'da değil**. Öneri:

`python
# app/rag/eval/retrieval_eval.py'a ek
def retrieval_metrics(suite_yaml: Path) -> dict:
    return {
        "recall@5": ...,
        "MRR": ...,
        "ndcg@5": ...,
        "mean_top1_distance": ...,
        "miss_rate": ...,  # top-1 distance > 0.8
    }
`

docs/maliyet-analizi-*.md formatında **docs/retrieval-kalite-haftalik.md** çıkar. Hybrid eklenip A/B karşılaştırması yapıldığında bunu görmek lazım.

### D. Cross-encoder re-ranker (Türkçe için)

ag_patterns'da yok ama state-of-the-art hybrid RAG'larda var: dense + BM25 → top-20 → **cross-encoder re-rank** → top-5. Türkçe için seçenekler:

- intfloat/multilingual-e5-large-instruct cross-encoder modunda
- BAAI/bge-reranker-v2-m3 (multilingual, Türkçe destekliyor)

Maliyet: GPU yoksa 5-20 chunk cross-encoder CPU ~200ms; production'da kabul edilebilir. F4'te Mursit-Base GPU planı var, oraya birlikte konabilir.

---

## Uygulama Yol Haritası — Önerilen Sıra

| Faz | Eklenti | Süre | Risk | Beklenen kazanç |
|---|---|---|---|---|
| **F2c** (önümüzdeki sprint) | Hybrid retrieval (BM25 + Dense + RRF) + TR normalizer | 1-2 gün | düşük | Recall **+30-50%**; A-yolu fallback'i azalt |
| **F2d** | Pre-LLM CRAG grader (Haiku 1-turn) | 1 gün | düşük | Cost **-15-25%**; halüsinasyon erken kes |
| **F2e** | Confidence in YAML output + plan-aware cost cap | 1 gün | çok düşük | Daha iyi cost guard sinyalleri |
| **F2f** | Citation graph (mini, SQLite) | 2 gün | düşük | Cevaba "ilgili kararlar" bölümü; cost = 0 |
| **F2g** | Freshness-aware retrieval ranker | 0.5 gün | çok düşük | Mülga madde önerme riskini azalt |
| **F3** (sonra) | Cross-encoder re-ranker (CPU baseline) | 2 gün | orta | Hybrid recall'ı topla; MRR ↑ |
| **F4** | GraphRAG (networkx, NER lite) | 5-7 gün | orta | Yeni soru tipleri: "yerleşik içtihat", "tartışan kararlar" |
| **F5+** | Multimodal (müvekkil dosyaları + ColPali) | 2 hafta | yüksek | Production-grade dosya entegrasyonu |

**Toplam quick-win:** F2c+d+e+f+g birlikte ~5 gün, **eval recall ~%30 + cost ~%20 iyileşme**.

---

## Repo Karşılığı — ag_patterns'a Geri Bildirim

Yılmaz'ın eğitim repo'su pedagojik olarak çok iyi. Eklenebilirse fayda sağlayacak şeyler:

1. **README'ye "When to use each pattern" tablosu** — şu an her dosya tek başına; karşılaştırma yok. Önerim: TL;DR tablosu (yukarıdaki tablonun genelleştirilmişi).
2. **6. dosya:  6_corrective_with_grader.py** — pre-LLM grader pattern'ı ayrı bir örnek hak ediyor (CRAG'ın daha verimli versiyonu).
3. **7. dosya:  7_hybrid_with_reranker.py** — cross-encoder re-rank state-of-the-art pattern; mevcut hybrid örneği bunu sürpriz olmadan göstermiyor.
4. **xamples/turkish/** — her pattern'ın **Türkçe verili** versiyonu. Türkçe stop words, abbrev expansion, madde-no normalizasyonu sınıfta gerçek dünyaya köprü kurar. (Bu raporun BM25 bölümündeki _normalize_tr fonksiyonu örnek olabilir.)
5. **docs/EVALUATION.md** — eval olmadan RAG olmaz mesajı. Recall@K, MRR, nDCG formülleri + basit suite örneği.

---

## Kapanış

ag_patterns repo'su **doğru zihinsel modeli kuruyor**: RAG bir pipeline tipi değil, *adapte edilen bir tasarım uzayı*. 5 pattern bir spektrum sunuyor — production'da bunların **3'ünü birden** kullanıyoruz (Hybrid yokken bile Agentic, CRAG-lite, MCP fallback combine ediliyor).

Bu inceleme tek bir cümleye sığsa: **Hybrid'ı hemen koy. CRAG grader'ı hemen ekle. Graph'ı F4'e planla. Multimodal'i unut (şimdilik).**

— Ahmet Yıldırım
2026-05-17

> Notlar: Mevcut sistem kararları (3 venv, lokal MCP, mecellem vs trmteb A/B, scout, cost guard, circuit breaker, YAML protocol) **bunlar atılım değil iddialı seçimler**. RAG patterns'dan öğrenirken, bu seçimleri kaybetmemek önemli — her yeni katman onların üstüne biner, yerine geçmez.
