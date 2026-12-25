"""README.txt from a template plus the real numbers in the delivered files. usage: make_readme.py MODEL_DIR SAMPLE.java STATS.json"""
import sys, json, re, collections
mdir, sample, stats = sys.argv[1:4]
G = json.load(open(f'{mdir}/karaboran.geo.json'))['minecraft:geometry'][0]['bones']; A = json.load(open(f'{mdir}/karaboran.animation.json'))['animations']; ST = json.load(open(stats))
cubes = sum(len(b.get('cubes', [])) for b in G); faces = sum(len(c['uv']) for b in G for c in b.get('cubes', [])); keys = sum(len(v) for a in A.values() for b in a['bones'].values() for v in b.values())
D = dict(idle='Nefes alma; kafalar bağımsız (sağ hırlar, sol merakla bakınır)', walk='Ağır yürüyüş', run='Koşu, kanatlar yarı açık', sleep='Yerde uyuma', wake_up='Uyanma (uyku pozundan başlar)', look_around='Üç kafa bağımsız etrafı tarar', triple_roar='Üç kafa öne kükrer', alpha_roar='Kanatlar açık, göğe kükreme', threat_display='Alçalıp kanat kabartma, tehdit', hurt='Hasar alma', stagger='Sendeleyip geri adım', death='Yere yığılma, son karede kalır', regeneration='Çekirdeğe kapanıp yenilenme',
 takeoff='Çömelme, kanat açma, patlayarak kalkış', flight='Normal uçuş', fast_flight='Hızlı uçuş', glide='Süzülme', hover='Havada asılı kalma', ascend='Yükselme', dive='Dalış', turn_left='Sola yatarak dönüş', turn_right='Sağa yatarak dönüş', air_brake='Havada fren (uçuş -> hover)', aerial_roar='Havada kükreme (hover -> hover)', landing='Normal iniş (uçuş -> duruş)', heavy_landing='Dalıştan sert iniş (dive -> duruş)', wing_unfold='Kanat açma, açık kalır', wing_fold='Kanat kapatma (açık -> duruş)',
 triple_storm_beam='Üç kafa üç yöne ışın', triple_bite='Sol, sağ, orta sırayla ısırır', lightning_storm='Göğe bakıp yıldırım toplama', wing_hurricane='Beş güçlü çırpışla kasırga', twin_tail_strike='İki kuyruk ters yönlerden savrulur', energy_absorption='Orta kafa yukarıda, yanlar enerji emer', wing_lightning_burst='Enerji kanatlara yayılır, patlar', aerial_destruction='Havada hızlan, dal, yere çak (uçuş -> duruş)', ultimate_heart_of_the_storm='15 sn sinematik ultimate')
SUB = [('X_idle', 'Sakin duruş; kafayı yumuşakça geri bırakmak için'), ('X_look', 'Etrafa bakma'), ('X_roar', 'Kükreme'), ('X_bite', 'Isırma'), ('X_turn_left', 'Sola dönme, son karede kalır'), ('X_turn_right', 'Sağa dönme, son karede kalır'),
       ('storm_beam_X_charge', 'Enerji toplama, son karede kalır'), ('storm_beam_X_open', 'Ağzı açma, son karede kalır'), ('storm_beam_X_fire', 'Işın atma'), ('storm_beam_X_end', 'Işını bitirme')]
LT = {True: 'döngü', 'hold_on_last_frame': 'kalır', None: 'bir kez'}
def row(n):
    a = A['animation.karaboran.' + n]; d = D[n]
    return f"  {n:<30}{a['animation_length']:>6.2f} sn  {LT[a.get('loop')]:<8} {d}"
names = [k.split('.')[-1] for k in A]; heads = [n for n in names if re.match(r'(storm_beam_)?(center|left|right)_', n)]; B = [n for n in names if n not in heads]
i1, i2 = B.index('takeoff'), B.index('triple_storm_beam')
def head_row(pat, d):
    L = {x: [A['animation.karaboran.' + pat.replace('X', h) + x] for h in ('center', 'left', 'right')] for x in ('', '_air')}
    for v in L.values(): assert len({(q['animation_length'], q.get('loop')) for q in v}) == 1, pat
    q, r = L[''][0], L['_air'][0]; t = f"{q['animation_length']:.2f}" + (f" / {r['animation_length']:.2f}" if r['animation_length'] != q['animation_length'] else '')
    return f"  {pat:<22}{t:>11} sn  {LT[q.get('loop')]:<8} {d}"
assert len(heads) == 60, len(heads)
ev = collections.OrderedDict()
for n, a in A.items():
    for s in a.get('timeline', {}).values():
        for f, args in re.findall(r"(\w+)\(([^)]*)\)", s): ev.setdefault(f, args)
def marks(n, pick): return ', '.join(f'{float(t):.2f}' for t, s in A['animation.karaboran.' + n].get('timeline', {}).items() if pick in s)
MEAN = dict(camera_shake='kamera sarsıntısı (şiddet, saniye)', footstep='ayak yere bastı', roar='kükreme sesi (kemik, ses perdesi)', wind='rüzgâr dalgası (kemik, yarıçap)', glow='parlamayı değiştir (normal | charge | charge_center/left/right | wing, hedef 0-1, saniye)', shockwave='şok dalgası (kemik, yarıçap)', knockback='savurma (kemik, yarıçap, kuvvet)', launch='ayaklar yerden kesildi', wing_beat='güçlü kanat darbesi (kemik, kuvvet)', touchdown='yere temas anı', dust='toz bulutu', crater='zemin çatlağı (kemik, yarıçap)', beam_start='ışını başlat', beam_stop='ışını durdur', beam_ready='ağız açıldı', charge_start='enerji toplama başladı', smoke='ağızdan duman', bite='ısırık hasar anı (kemik, çarpan)', lightning='yıldırım düşür (kemik, adet)', storm_start='fırtınayı başlat (kemik, saniye)', storm_stop='fırtınayı durdur', hurricane='kasırga dalgası (kemik, seviye)', push='itme (kemik, yarıçap, kuvvet)', tail_swing='kuyruk savruluşu başladı', tail_hit='kuyruk hasar anı (kemik, çarpan)', spark='kıvılcım', absorb_start='enerji emme başladı (kemik, saniye)', absorb_pulse='emme darbesi (kemik, seviye)', absorb_stop='enerji emme bitti', burst='elektrik patlaması (kemik, yarıçap)', dive_trail='dalış izi', heal_start='yenilenme başladı', heal_pulse='iyileşme darbesi', heal_burst='iyileşme patlaması', hiss='tıslama', hurt='hasar sesi', rumble='yer gürlemesi')
miss = [e for e in ev if e not in MEAN]; assert not miss, miss
fx = [b['name'] for b in G if b['name'].endswith('_fx')]
wing = [b['name'] for b in G if b['name'].startswith('Right_Wing_')]
code = open(sample, encoding='utf-8').read(); code = re.sub(r'^package .*?\n+', '', code)
T = f"""KARABORAN - KARA FIRTINA TİTANI
Minecraft Java 1.21.1 | NeoForge | GeckoLib 4.9.x | Blockbench 5
================================================================

Karaboran özgün bir yaratıktır: obsidyen zırhlı, iki bacaklı, sırtında kırık
bir "fırtına halkası" taşıyan üç başlı bir Titan. Üç kafatası bilerek farklıdır:
  TAÇ (orta)      lider; lir biçimli boynuzlar, uzun alın bıçağı, camgöbeği göz
  ÇEKİÇ (sağ)     saldırgan; koç boynuzları, alt çene dişleri, mor göz
  FISILTI (sol)   meraklı; ince uzun burun, yelken kulaklar, su yeşili göz
Sağ kuyruk orak, sol kuyruk çatal uçludur.


1. PAKETTEKİ DOSYALAR
---------------------
  karaboran.bbmodel                Blockbench projesi (model + 4 texture + {len(A)} animasyon)
  karaboran.geo.json               GeckoLib modeli
  karaboran.animation.json         GeckoLib animasyonları
  karaboran.png                    Ana texture, 1024x1024
  karaboran_emissive.png           Normal parlama: gözler, hafif boğaz ve çekirdek
  karaboran_charge_emissive.png    Enerji toplama: ağız içi, boyun damarları, göğüs, dikenler
  karaboran_wing_emissive.png      Kanat damarları
  README.txt                       Bu dosya

  {len(G)} kemik, {cubes} küp, {faces} yüzey (gömülü yüzeyler silindi), {keys} anahtar kare.


2. BLOCKBENCH'TE AÇMA
---------------------
  1) Blockbench 5 kullan.
  2) File > Plugins içinden "GeckoLib Models & Animations" eklentisini kur.
  3) karaboran.bbmodel dosyasını aç. Edit, Paint ve Animate sekmelerinin hepsi düzenlenebilir.
  Eklenti yoksa Blockbench uyarı verir ve dosyayı "Generic Model" olarak açar.
  Değişiklikten sonra dışa aktarma: File > Export > Export GeckoLib Model ve
  File > Export > Export GeckoLib Animations.


3. MODA YERLEŞTİRME
-------------------
  assets/<modid>/geo/entity/karaboran.geo.json
  assets/<modid>/animations/entity/karaboran.animation.json
  assets/<modid>/textures/entity/karaboran.png  (ve üç *_emissive.png)
  Bu yollarla DefaultedEntityGeoModel(modid, "karaboran") dosyaları kendisi bulur.


4. BOYUT
--------
  Ölçek 1.0 iken: yükseklik {ST['h']:.1f}, kanat açıklığı {ST['w']:.1f}, uzunluk {ST['l']:.1f} blok.
  Değiştirmek için renderer içinde withScale(x) yeter: 0.5 = yarı boy, 1.5 = bir buçuk kat.
  Ölçeği değiştirirsen hasar yarıçaplarını ve yürüme hızını da aynı oranla çarp.


5. KEMİKLER
-----------
  Boyunlar   Center_Neck_01..12, Left_Neck_01..12, Right_Neck_01..12
  Kafalar    Center_Head / Left_Head / Right_Head  +  *_Jaw
  Kanatlar   Left_Wing_* ve Right_Wing_*: kanat başına {len(wing)} hareketli kemik
             (Root, Upper, Forearm, Hand, Thumb, Finger_1A..4B, Membrane_*)
  Kuyruklar  Tail_Root_01..03, sonra Left_Tail_01..16 + Tip, Right_Tail_01..16 + Tip
  Bacaklar   *_Thigh, *_Shin, *_Ankle, *_Foot, *_Toe_1..4
  Gövde      Body, Hips, Spine, Chest, Storm_Core, *_Spire_1..5, *_Mane, *_Hip_Sail_1..3
  Left/Right yaratığın kendi soluna ve sağına göredir.

  Efekt bağlantı kemikleri (bağlı oldukları parçayla birlikte hareket eder):
    {', '.join(fx[:5])},
    {', '.join(fx[5:10])},
    {', '.join(fx[10:])}


6. ANİMASYONLAR ({len(A)} adet)
----------------------------
  Tam ad: animation.karaboran.<ad>

  TEMEL
{chr(10).join(row(n) for n in B[:i1])}

  UÇUŞ
{chr(10).join(row(n) for n in B[i1:i2])}

  SALDIRI VE ULTIMATE
{chr(10).join(row(n) for n in B[i2:])}

  BAĞIMSIZ KAFALAR ({len(heads)} klip; yalnızca o kafanın boyun, kafa ve çene kemiklerini oynatır)
  X yerine center, left veya right yaz. Yerde ve hover'da bu adları, flight, glide ve
  dönüşlerde sonuna _air eklenmiş hâlini kullan (ör. storm_beam_left_fire_air).
{chr(10).join(head_row(*q) for q in SUB)}


7. NASIL BİRLEŞTİRİLİR
----------------------
  * Yer animasyonları duruş pozunda başlar ve biter; hava animasyonları uçuş ya da hover
    pozunda. Tabloda (uçuş -> duruş) gibi notlar geçişi gösterir.
  * Tek kafa ışını: storm_beam_X_charge > _open > _fire (ışın sürdükçe döner) > _end
    charge, open ve turn klipleri "son karede kalır" türündedir. RawAnimation zincirinde
    LoopType.PLAY_ONCE ile çağır, yoksa GeckoLib ilk halkada bekler.
  * Kafa animasyonlarını ayrı bir AnimationController'da çalıştır ve bunu gövde
    denetleyicisinden SONRA ekle. Yaratık yürürken bir kafa ısırabilir, diğeri ışın atabilir.
  * GeckoLib bir denetleyici durduğunda geçiş yapmaz. Dönük kalmış bir kafayı bırakırken
    önce X_idle'a geç, birkaç tick sonra denetleyiciyi durdur.
  * Işınlar yaklaşık 20 derece aşağı bakar (yere 50-75 blok ileride değer). Hedefe nişan için
    örnek koddaki aim() yöntemiyle boyunları döndür.
  * Ayak kaymaması için hız: walk = {ST['walk']:.2f} blok/tick, run = {ST['run']:.2f} blok/tick (ölçek 1.0).
    Farklı hızda setAnimationSpeed(gerçekHız / buHız) kullan.
  * landing ayak teması {marks('landing','touchdown')} sn'de, heavy_landing {marks('heavy_landing','touchdown')} sn'de, aerial_destruction {marks('aerial_destruction','touchdown')} sn'de.
    Animasyonu yere değmeden bu kadar önce başlat. takeoff'ta yukarı hızı {marks('takeoff','launch')} sn'deki
    launch işaretinde ver.


8. ZAMAN İŞARETLERİ
-------------------
  Animasyonların "timeline" kanalında duran komutlardır. GeckoLib bunları
  setCustomInstructionKeyframeHandler ile sana verir. Biçim: ad(değer,değer);
{chr(10).join(f'    {e:<14}{MEAN[e]}' for e in ev)}


9. PARLAMA KATMANLARI
---------------------
  Üç harita da ana texture ile aynı UV'yi kullanır, saydam yerler parlamaz.
  Normalde yalnızca karaboran_emissive çizilir; vücut parlamaz. Enerji toplarken
  charge ve wing katmanlarının gücünü 0'dan 1'e çıkar ("glow" işaretleri bunu söyler).
  Gücü 0 olan katmanı hiç çizme; örnek kod böyle yapar. Tek kafa enerji toplarken
  yalnızca o boynun parlaması için charge haritası örnekte kemik kemik çizilir.
  GeckoLib'in hazır AutoGlowingGeoLayer'ını kullanmak istersen karaboran_emissive.png
  dosyasını karaboran_glowmask.png adıyla kopyalaman yeterli.


10. PERFORMANS VE DİKKAT
------------------------
  * Yüzey başına UV kullanıldı ve görünmeyen yüzeyler çıkarıldı. Yine de bu bir boss
    modelidir; aynı anda bir-iki tane için uygundur.
  * Model çarpışma kutusundan çok büyük: entity'de noCulling = true yap, yoksa
    kutu ekrandan çıkınca yaratık kaybolur.
  * Zarlar tek yüzlü düzlemdir. GeckoLib'in varsayılan entityCutoutNoCull türünü
    değiştirme; culling açılırsa kanadın altı görünmez.
  * Işın, yıldırım ve toz efektleri bu pakette yoktur; bağlantı kemikleri ve zaman
    işaretleri onlar için hazırdır.


11. DOĞRULAMA
-------------
  Blockbench {ST['bb']} + GeckoLib eklentisi {ST['plugin']}: proje açıldı, {ST['bb_err']} hata, {ST['bb_warn']} uyarı; Blockbench'ten
  yeniden dışa aktarılan geometri ve {keys} anahtar kare bu dosyalarla aynı.
  GeckoLib 4.9.6 (Minecraft 1.21.1 / NeoForge 21.1.268 sınıflarıyla): model ve {len(A)}
  animasyon yüklendi, bilinmeyen kemik 0, duruş pozunda en büyük köşe farkı {ST['rest']} birim.
  Oyun içinde, çalışan bir modda denenmedi; aşağıdaki örnek kod yalnızca derlenerek sınandı.


12. ÖRNEK KOD
-------------
{code.strip()}
"""
open(f'{mdir}/README.txt', 'w', encoding='utf-8-sig', newline='\r\n').write(T); print(len(T.splitlines()), 'lines;', len(ev), 'event types')
