# Arrows Solver — Proje Durumu

Bu doküman yeni Claude sohbetinde projeye hızlı bağlam sağlamak için. Yeni sohbette tek mesaj yeter:
> Proje klasöründeki `PROJECT_STATUS.md`'yi oku ve devam edelim.

---

## Proje Amacı

LDPlayer Android emülatöründe "Arrows" puzzle oyununu otomatik çözüp, çözdüğü her seviyeden **data toplayan** Python botu. Asıl amaç game deconstruction — 100+ seviye çözüp level design'ı analiz etmek (grafikler için).

**Kısıtlar**: Sadece ADB screenshot + tap + Win32 mouse drag. Hack/APK mod/memory read YOK.

**Kullanıcı (EnesPaşa) tercihleri**:
- Türkçe konuş
- Token tasarrufu — kısa cevaplar
- Önce planla, sonra kodla
- Logları belirgin yaz, debug image kaydet

---

## Mimari

**Stack**: Python 3.14, OpenCV, NumPy, win32 (ctypes), pytesseract (OCR), ADB (LDPlayer emulator).

**Dosyalar**:
- `solve_global.py` — ana script, while True loop, menü tespit + zoom + map + solve + cleanup + data save
- `puzzle_map.py` — `PuzzleMap` class. View'ları phaseCorrelate ile stitch eder. `stitched_screenshot`, `stitched_dark_mask`, `localize_view`, `required_offset_for`
- `arrowhead_scanner.py` — `ArrowheadScanner.scan()` template matching (4 yön × 7 scale), `_classify_color` (black/red/blue/unknown), `fast_find` (ROI tek-yön)
- `solve_oneshot.py` — yardımcılar: `find_arrow_bodies` (connected components), `build_dependency_graph`, `topo_sort`, `arrow_tap_position`, `pan_screen`, `edge_overflow`, `stop_key_pressed`
- `controller.py` — ADB interface (screenshot, tap, swipe)
- `win32_input.py` — `mouse_pan` ease-out + 180ms settle, `force_foreground`, `is_key_pressed_global` (END/F12 kill switch)
- `zoom_controller.py` — Ctrl+wheel zoom via SendInput
- `config.json` — adb_serial, window_title, zoom_x_rel=0.6, zoom_y_rel=0.6

**Output klasörü**: `metrics/` (oluştu, JSON+CSV)

---

## Çalışan Akış (Stable)

1. **Menüden başlat**: bot ekran görüntüsü alır, `detect_menu_button` → Seviye text bulursa Oyna'ya basıp puzzle yüklenmesini bekler
2. **Zoom out** (Ctrl+wheel, 10 step, x_rel=0.6 y_rel=0.6)
3. **Map fazı**: yatay sweep (sol uca → sağ uca), her view'de scanner.scan + PuzzleMap.add_view. phaseCorrelate ile global offset
4. **Solve hazırlığı**: composite RGB stitch → find_arrow_bodies (connected components) → build_dependency_graph → spatial_topo_sort (X weighted 4× for horizontal locality)
5. **Execute**: her arrow için fresh ss + localize + fast_find (1 yön ROI ~70px) + visual confirm + arrow_tap_position + controller.tap (hold_ms=60). Önceki tap'in verify'ı aynı scan'de yapılır; FAILED-still-black ise pure input tap retry (hold_ms=0)
6. **Cleanup (conservative)**: edge_overflow olmayan kenara çıkan ok'lara basar; off-screen blocker riski olan ok'lara basmaz. n_x_views kadar sola pan → sağa sweep + solve_current_view (local dep graph)
7. **Level-end detection**: `detect_via_seviye` Seviye text bulursa cleanup atlanır
8. **Data save**: `save_level_metrics` → `metrics/NNN_<slug>.json` + `metrics/levels.csv` append
9. **Menüye dönüş**: Oyna butonunu bulup tıklar, yeni puzzle için döngü

**Kill switch**: END / F12 (global GetAsyncKeyState), `"` (terminal focus'lu)

---

## OCR Setup (Seviye text okumak için)

1. `pip install pytesseract` ✓ kuruldu
2. Tesseract binary indir: https://github.com/UB-Mannheim/tesseract/wiki → `tesseract-ocr-w64-setup-*.exe`
3. Default path'e kur (`C:\Program Files\Tesseract-OCR`) — kod otomatik bulur

Çıktı: `[LEVEL] >>> Seviye 74 Süper Zor <<<`

---

## Data Collection (Şu an üzerinde çalışılıyor — KISMEN BİTTİ)

`metrics/levels.csv` ve `metrics/NNN_<slug>.json`'a kaydedilen alanlar:

**Kimlik**: `timestamp, puzzle_num, level_text, result`
**Zaman**: `solve_time_s, map_time_s, main_solve_time_s, cleanup_time_s`
**Boyut**: `arrow_count, view_count, puzzle_w, puzzle_h, puzzle_aspect`
**Yön dağılımı**: `dir_up, dir_down, dir_left, dir_right`
**Dep graph**: `max_in_degree, max_out_degree, graph_depth, free_starts, components, avg_in_degree`
**Bot performans**: `pans, retries, skips, cleanup_taps`

`save_level_metrics()` fonksiyonu solve_global.py'de var. Map_puzzle sonu + solve sonu hesaplanıyor.

---

## Sonraki Adımlar (Pending)

Kullanıcı planı onayladı, kısmen koda işlendi. Hâlâ TODO:

1. **Test**: Mevcut metric collection'ı bir puzzle çözüp `metrics/` klasöründe ne çıktığına bak. CSV/JSON beklendiği gibi mi?
2. **Fail handling**: Yeniden Başlat dialog'una basıldığında result="failed" kaydet, can sayısını track et (Can kalmadı dialog'unu yakalayalım — `[heart] x 0` mı?)
3. **Avg path length**: her arrow'un tip'ten ileri yürüyüp ekran kenarına/blocker'a kadar olan mesafenin ortalaması (metric olarak ekle)
4. **Cluster analysis**: k-means ile arrow'ları gruplandır (level "bölgeli" mi?)
5. **Grafik üretici script**: `analyze_metrics.py` — CSV'yi okuyup matplotlib ile zorluk eğrisi, dep depth dağılımı, vs. çizer

---

## Kalibrasyon (KRİTİK — DEĞİŞTİRME)

Bu değerler test edilmiş, çalışıyor. Yeni sohbette **mutlaka korunmalı**:

- **`--tap-offset-y` default = 0.7** — Oyunun hit detection'ı tap konumunu yukarıda algılıyor; tıklamayı bbox yüksekliğinin %70'i kadar aşağıya kaydırıyoruz. (Eski 0.5 yetersizdi, 0.0 hep yan arrow'a basıyordu.)
- **`--tap-hold-ms` default = 60** — Pure input tap yerine 60ms swipe. Bu hold süresi en stabil. (120ms ve double-tap denendi, daha kötü oldu.)
- **`--pan-distance` = 0.32, `--pan-duration-ms` = 550** — Stable.
- **`scanner.scales` = [0.55, 0.70, 0.85, 1.0, 1.15, 1.3, 1.5]** — Küçük scale (0.40, 0.50) eklemek NMS'i bozdu.
- **`scanner.threshold` = 0.74** — Template match eşiği.
- **`roi_top=130, roi_bottom_skip=110`** — Üst ◀↻ + alt ### bandını filtreler.
- **`bottom_ui_band = 110`** — Tap clamp seviyesi.

## Verify+Retry Mekanizması — KAPALI

Önceden `last_tapped` verify edip FAILED-still-black olursa retry yapıyordu. **False positive yaratıp yan arrow'a basıyordu, kaldırıldı.** Yeniden eklemek istersen önce `time.sleep(0.3)` ve `radius < 10px` ile dene.

## Bilinen Bug'lar / Hassas Noktalar

- **Süper Zor seviyelerde Oyna tespiti**: HSV blue-mask + diff_bottom+40 aşağıdaki en büyük blue blob. Çalışıyor.
- **OCR boş döndüğü oluyor**: ilk denemede empty, sonra tekrar tarayınca buluyor. Retry mantığı kurulmuş.
- **Dikey 2D map iptal**: `need_up = False`, `need_down = False`. Yatay puzzle'lar çalışıyor. Dikey gerektiren puzzle'lar fail eder şu an.
- **Fling önleme**: `mouse_drag` cubic ease-out + 180ms hold

---

## Çalıştırma

```powershell
cd "C:\Users\YAMY STUDIO\Documents\Claude\Projects\ArrowsSolver"
python solve_global.py
```

LDPlayer ile ADB bağlı olmalı. Bot menüden ya da puzzle'dan başlatılabilir (menüden tercih edilir).

**Kill**: END veya F12

---

## Önemli Kullanıcı Geri Bildirimleri (Önceki Sohbetlerden)

- Bot mouse'u sürekli LDPlayer'a alıyor → terminal focus'unu çalmamalı → kill switch global olmalı (yapıldı: END/F12)
- Pan sonrası fling → ekran kaymaya devam ediyordu → ease-out + settle (yapıldı)
- Cleanup'ta UI ikonlarını ok sanma → level-end detection eklendi (yapıldı: Seviye text varsa skip)
- Üst Meydan Oku Oyna butonuna basma → exclusion zone + Seviye-anchored detection (yapıldı)
- Süper Zor seviyelerde tap yanlış yere → HSV blue blob below diff_bottom (yapıldı, test bekliyor)
- "Seviye yazısının altından çizgi indir, beyaz değişince bas" → bu fikri büyük blue blob arama olarak uyarlandı

---

## Son Sohbet Bittiği Yer

Data collection metric'leri solve_global.py'ye eklendi. `save_level_metrics()` ve `metrics["..."]` güncellemeleri yerinde. Test edilmemiş.

**Yeni sohbette yapılacak ilk şey**: Botu çalıştırıp `metrics/levels.csv` çıktısına bak. Beklendiği gibi yazıyor mu? Düzgünse fail handling + analiz scriptine geç.
