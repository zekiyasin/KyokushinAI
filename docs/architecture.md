# Mimari — `src/kyokushinai/`

Paket yedi katmandan oluşur; hiçbir modül `data/` (ham veri) veya `private/` altına dokunmaz,
yalnız `data/anon/` okunur (AGENTS §5 #6).

| Katman | Modül | Sorumluluk |
|---|---|---|
| Anonimleştirme & denetim | `anonymize.py`, `leakcheck.py` | Arşivdeki ham CSV'leri `data/anon/`'a dönüştürür (`A1–A8`, `R01–R42`, `E01–E10`) ve ad sızıntısı tarar. |
| Veri & şema | `data.py` | `data/anon/{ratings,attributes,results}.csv` tablolarını yükler, şemayı doğrular (`SchemaError`), `pair_summary` ve `first_response_only` (K-5) sağlar. |
| Özellik & uyum (Faz 1) | `features.py`, `agreement.py`, `eval.py`, `models.py`, `permcheck.py` | Değerlendiriciler arası uyum (ICC, Krippendorff α), simetrik eşleşme özellikleri (22 sütun), üç grup bazlı değerlendirme protokolü (`athlete_out`, `pair_out`, `respondent_grouped`), `ridge` / `random_forest` / `gradient_boosting` karşılaştırması ve permütasyon sağlaması. |
| Amaç & olasılık (Faz 2) | `winprob.py`, `objective.py` | Varsayılan lojistik kazanma olasılığı `W` (`K-7`) ve tek kura amaç fonksiyonu `Problem.score` / `Problem.breakdown` (`AGENTS §6`). |
| Arama & kararlılık (Faz 2) | `exhaustive.py`, `stability.py`, `synthetic.py`, `localsearch.py` | `N <= 8` için tam arama (`n_distinct`), yeniden örnekleme kararlılığı, `N >= 16` sentetik örnek üreteci ve ortak bütçeli (`BudgetedObjective`) `random_search`, `hill_climb`, `simulated_annealing`. |
| Öneri & puanlama (Faz 2.5) | `recommend.py` | Bilinen `A1–A8` (anket ortalaması) veya yeni katılımcılar (otomatik `ridge/all` vs `ridge/overall`, K-12) için fikstür puanlama (`score_fixture`) ve en yüksek puanlı fikstür önerisi (`recommend_fixture`, `N <= 8` tam arama / `N > 8` `hill_climb`). |
| Pekiştirmeli öğrenme (Faz 3) | `env.py`, `dqn.py`, `rl_benchmark.py` | Çıkmazsız aksiyon maskeli `BracketEnv` (bay destekli), PyTorch maskeli Double-DQN (`masked_dqn`), `sb3-contrib` `MaskablePPO` (`maskable_ppo`) ve beş çözücülü eşit çağrı / eşit duvar saati kıyaslaması. |
| Görsel vitrin & arayüz | `ui.py`, `static/` | Standart kütüphane (`ThreadingHTTPServer`) tabanlı yerel web stüdyosu: etkileşimli kura ağacı (1. tur takaslı canlı puanlama), ısı haritaları ve `D-1..D-12` deney vitrini. |

## Bay (BYE) temsili (`K-13`)

- Herhangi bir `N >= 2` katılımcı sayısı `M = 2**ceil(log2(N))` slota (`B = M - N` bay) genişletilir.
- `BYE` yalnız 1. turda yer alır; bay-bay eşleşmesi yasaktır; bay maçının seyir zevki katkısı 0'dır
  ve gerçek sporcu 2. tura `1.0` olasılıkla geçer.
- `Problem.enjoyment` ve `Problem.win` dışarıya `(N, N)` boyutunda kalır; bay dolgusu içsel
  `_e_pad` / `_w_pad` `(M, M)` matrislerinde tutulur ve `N = 2**m` için mevcut çekirdekle özdeştir.
- `Constraints` içinde `seeds` verilmişse ilk `min(B, len(seeds))` seri başının 1. turda bay
  alması zorunludur.
