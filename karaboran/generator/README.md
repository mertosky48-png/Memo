# Karaboran üreticisi

`../model` klasöründeki bütün dosyalar bu koddan üretilir.

```sh
pip install numpy scipy numba pillow
python3 package_model.py ../model          # model, texture, animasyon ve .bbmodel (yaklaşık 20 sn)
python3 run_qa.py 5                        # iç içe geçme ve zemine batma ölçümü (5 birimden büyükler)
python3 verify/stats.py ../model stats.json && python3 make_readme.py ../model ornek/Ornek.java stats.json
```

| Neyi değiştirmek istiyorsun? | Dosya |
|---|---|
| Şekil, kemikler, oranlar | `kb/shape.py` |
| Renkler, pullar, parlama | `kb/paint.py` (`RAMPS`, `GLOW`) |
| Hareketler ve zaman işaretleri | `kb/anims.py` |
| Bacak IK'sı, boyun/kuyruk fiziği, kanat katlanması | `kb/rig.py` |

`preview/` tarayıcı tabanlı önizleme (Node, Playwright ve `THREE_DIR` ile three.js gerekir),
`verify/` gerçek Blockbench ve GeckoLib ile karşılaştırma testleridir.
`ornek/Ornek.java` pakete girmez; README'deki örnek kodun derlenerek sınanmış hâlidir.
