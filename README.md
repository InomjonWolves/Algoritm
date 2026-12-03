# Futbol natijalarini bashorat qilish algoritmi

Bu loyiha futbol o'yinida kim yutishini **ehtimollik** ko'rinishida bashorat qiladi:
G'alaba / Durang / Mag'lubiyat foizlari, kutilayotgan gollar (xG) va eng ehtimolli hisoblar.

Maqsad: futbolni raqamlar orqali tushunish va professional futbol tahlilchisi
(football data analyst) bo'lish uchun kerakli ko'nikmalarni amalda o'rganish.

## Muhim haqiqat: 100% to'g'ri topib bo'lmaydi

Futbolda gollar kam uriladi, shuning uchun tasodif juda katta rol o'ynaydi. Dunyodagi eng
yaxshi modellar va bukmekerlar ham:

| Musobaqa turi | Eng yaxshi modellar to'g'ri topadi |
|---|---|
| Klub ligalari (APL, La Liga...) | ~50-55% |
| Terma jamoalar (kuchlar farqi kattaroq) | ~60-63% |

Shuning uchun asl maqsad "har doim to'g'ri topish" emas, balki **to'g'ri ehtimollik
berish**: model "60%" desa, shunday o'yinlarning taxminan 60 foizida haqiqatan yutish kerak.
Professional tahlilchilar ham aynan shu bilan baholanadi.

## Hozirgi natijalar

Har bir o'yinni bashorat qilishda model faqat o'sha kungacha bo'lgan ma'lumotni ko'rgan.
Log loss va RPS qanchalik kichik bo'lsa, ehtimolliklar shunchalik aniq.

### Terma jamoalar (2022-yil yanvar - 2026-yil noyabr, 5246 ta o'yin)

| Model | To'g'ri topdi | Log loss | RPS |
|---|---|---|---|
| Bazaviy (faqat natijalar chastotasi) | 47.9% | 1.049 | 0.229 |
| Elo reyting | 60.5% | 0.873 | 0.172 |
| Dixon-Coles Poisson | 60.7% | 0.864 | 0.169 |
| **Ansambl (Elo + Dixon-Coles)** | **60.7%** | **0.860** | **0.168** |

Faqat rasmiy o'yinlarda (o'rtoqlik o'yinlarisiz) ansambl 61.5% ni to'g'ri topgan.

### Klub ligalari: top-5 liga (2022/23 - 2026/27 mavsum boshi, 7180 ta o'yin)

APL, La Liga, Seriya A, Bundesliga va Liga 1. Bu yerda bukmeker bilan solishtirsa bo'ladi.

| Model | To'g'ri topdi | Log loss | RPS |
|---|---|---|---|
| Bazaviy (faqat natijalar chastotasi) | 43.8% | 1.072 | 0.230 |
| Elo reyting | 52.6% | 0.985 | 0.200 |
| Dixon-Coles (gollar + zarbalar) | 52.8% | 0.986 | 0.200 |
| **Ansambl** | **53.0%** | **0.983** | **0.1995** |
| Bukmeker (bozor o'rtachasi) | 54.1% | 0.969 | 0.1950 |

Bukmeker hali biroz oldinda: u tarkiblar, jarohatlar, xG kabi bizda yo'q ma'lumotlardan
foydalanadi. Pul tikish simulyatsiyasida model bukmekerdan 5%+ yuqori baho bergan natijalarga
tikilganda ROI -16% chiqdi. Demak, model bozor bilan kelishmagan joylarda, odatda, bozor haq.
Keyingi qadamlar shu farqni qisqartirishga qaratilgan.

### Jonli sinovlar (2026-yil 2-dekabr)

Modelni haqiqiy o'yinlarda, o'yin davomida sinab ko'rdik. Batafsil hisobotlar `reports/` papkasida.

| O'yin | O'yin oldi bashorati | Natija | Baho |
|---|---|---|---|
| Real Sociedad 0:4 Real Madrid | 19% / 23% / **58%** | Real Madrid yutdi | G'olib to'g'ri topildi. Hisob topilmadi: 0:4 ehtimoli 2.9% edi |
| Chelsea 2:1 Crystal Palace | **56%** / 23% / 21% | Chelsea yutdi | G'olib to'g'ri topildi. Hisob 3-o'rinda edi (9.9%) |

Ikkala o'yinda ham g'olib to'g'ri topildi, lekin ikki o'yin hech narsani isbotlamaydi: modelning
haqiqiy sifati yuqoridagi minglab o'yinlik backtestda o'lchanadi. Chelsea o'yinida bashorat o'yin
boshlangandan keyin so'ralgan, shuning uchun u to'liq "oldindan" hisoblanmaydi. Buni oldini olish
uchun bashoratlar jurnali qo'shildi (pastda, 5-bo'lim).

## O'rnatish va ishlatish

### 1. Bir martalik sozlash

1. **Python 3.10 yoki yangisini** o'rnating: [python.org/downloads](https://www.python.org/downloads/).
   Windows'da o'rnatishda **"Add Python to PATH"** belgisini qo'ying.
2. **Git** o'rnating: [git-scm.com](https://git-scm.com/downloads). Git bo'lmasa, GitHub sahifasidagi
   **Code -> Download ZIP** tugmasi orqali yuklab, arxivni ochsangiz ham bo'ladi.
3. Terminalni oching (Windows: "Command Prompt" yoki "PowerShell", Mac: "Terminal") va yozing:

```bash
git clone https://github.com/InomjonWolves/Algoritm.git
cd Algoritm
pip install -r requirements.txt
python -m futbol download
```

`download` buyrug'i terma jamoalar (~50 000 o'yin) va klub ligalari (~240 000 o'yin) bazalarini,
hamda top-5 liganing joriy mavsum natijalarini yuklab oladi (internet kerak, ~50 MB).

Mac yoki Linux'da `python` va `pip` ishlamasa, `python3` va `pip3` deb yozing.

#### Telefonda (Android, Termux)

Termux'ni **F-Droid**'dan o'rnating (Google Play'dagi versiya eskirgan). Keyin:

```bash
pkg update && pkg upgrade
pkg install python python-numpy python-scipy python-pandas git
git clone https://github.com/InomjonWolves/Algoritm.git
cd Algoritm
python -m futbol download
```

`pip install -r requirements.txt` ni Termux'da **ishlatmang**: pip numpy va scipy'ni telefonda
noldan kompilyatsiya qilishga urinadi, bu juda uzoq va ko'pincha xato bilan tugaydi. `pkg` bilan
o'rnatilgan versiyalar yetarli. Ekran o'chganda ham `--watch` ishlashi uchun avval
`termux-wake-lock`, ishdan keyin `termux-wake-unlock` yozing. Yangi versiya: `git pull`.
(Termux paketlari borligi tekshirilgan, lekin dastur telefonda sinalmagan.)

### 2. Har hafta (o'yinlardan oldin)

```bash
python -m futbol update               # top-5 liganing so'nggi natijalari
python -m futbol update E1 N1 P1 T1   # boshqa ligalar kerak bo'lsa
python -m futbol download international   # terma jamoalar bazasini yangilash
```

Asosiy klub bazasi har doim ham so'nggi haftalarni o'z ichiga olmaydi. `update` joriy mavsum
natijalarini ikki manbadan oladi: football-data.co.uk (natijalar, zarbalar, koeffitsiyentlar)
va ESPN (natijalar va zarbalar, o'yindan bir necha soat o'tib yangilanadi). Bashorat chiqishidagi
"ma'lumot ... gacha" qatoriga qarang: sana so'nggi turga yaqin bo'lishi kerak.

### 3. Bashorat qilish

Klub jamoalari uchun liga avtomatik topiladi. Jamoa nomlari ingliz tilida, football-data.co.uk
dagidek yoziladi (masalan `"Man United"`, `"Nott'm Forest"`). Nom noto'g'ri bo'lsa, dastur
o'xshash nomlarni taklif qiladi.

```bash
python -m futbol predict Uzbekistan Iran            # Uzbekistan uyida
python -m futbol predict Spain Argentina --neutral  # neytral maydon
python -m futbol predict Arsenal Chelsea
python -m futbol predict Barcelona "Real Madrid"
```

```
Arsenal - Chelsea  (Arsenal uyida)
Angliya - Premier liga (E0), ma'lumot 2026-08-31 gacha
Elo reyting: 1858 vs 1645
Kutilayotgan gollar (xG): 1.93 - 0.86

                               G`alaba    Durang  Mag`lub.
Elo                              67.3%     19.3%     13.4%
Dixon-Coles                      61.6%     23.0%     15.4%
Ansambl (yakuniy)                64.4%     21.2%     14.4%

Bashorat: Arsenal g'alabasi (64.4%)
Eng ehtimolli hisoblar: 2:0 (11.4%), 1:0 (11.1%), 1:1 (11.0%), 2:1 (9.8%), 3:0 (7.3%)
2.5 dan ko'p gol: 52.8%   Ikkala jamoa gol uradi: 50.2%
Adolatli koeffitsiyentlar (1 X 2): 1.55  4.72  6.95
```

### 4. Jonli rejim (o'yin davomida)

`live` buyrug'i ESPN'dan bugungi o'yinlarni, jonli hisob va daqiqani oladi. Avval ligadagi
so'nggi natijalar bilan modelni yangilaydi, keyin har bir o'yin uchun o'yin oldi va hozirgi
ehtimolliklarni ko'rsatadi:

```bash
python -m futbol live                                     # top-5 ligada bugungi o'yinlar
python -m futbol live --league SP1 --team sociedad --watch 300   # har 5 daqiqada, o'yin tugaguncha
python -m futbol live Sociedad "Real Madrid" --score 0-1 --minute 30   # hisobni qo'lda kiritish
```

```
Real Sociedad 0:0 Real Madrid  (JONLI, 14')
                           G`alaba  Durang Mag`lub
  O`yin oldi bashorati     19.4%   22.8%   57.8%
  Hozir (14', 0:0)         19.6%   25.6%   54.8%
  Keyingi gol: Real Sociedad 31% | gol bo'lmaydi 9% | Real Madrid 59%
  Qolgan vaqtda kutilayotgan gollar: 0.81 - 1.55
```

Jonli model qanday ishlaydi: o'yin oldidan har bir jamoa nechta gol urishi kutiladi. O'yin
ketayotganda shu kutilmaning qolgan vaqtga mos ulushi qoladi. Yakuniy hisob esa joriy hisobga
qolgan vaqtdagi gollar qo'shilgani bo'ladi.

#### API-Football: haqiqiy xG va qizil kartochkalar

[API-Football](https://dashboard.api-football.com) kaliti bo'lsa (bepul: kuniga 100 so'rov),
`live` jonli o'yinlarning **haqiqiy xG** va **qizil kartochkalarini** ham hisobga oladi:

* xG: jamoa shu o'yinda qancha imkoniyat yaratgani o'yin oldi bahosi bilan aralashtiriladi
  (o'yin oldi baho ~2 o'yinlik dalil deb olinadi, shuning uchun bir taym xG uni ozgina siljitadi);
* qizil kartochka: kamchilikda qolgan jamoa ~30% kam, raqibi ~30% ko'p gol uradi deb olinadi
  (ilmiy ishlardagi taxminiy qiymat, bizning backtestda hali tekshirilmagan).

Kalitni chatga yoki kodga yozmang, muhit o'zgaruvchisiga yozing:

```bash
# Windows (PowerShell)
$env:API_FOOTBALL_KEY="kalitingiz"
# Mac / Linux
export API_FOOTBALL_KEY="kalitingiz"

python -m futbol live --league SP1 --team sociedad --watch 300
```

Holat: bu qism haqiqiy o'yinda faqat birinchi taym davomida sinalgan (xG o'qildi va hisobga
olindi). Qizil kartochka tuzatmasi esa haqiqiy o'yinda hali ishlatilmagan.

Bitta yangilanish 2 ta so'rov sarflaydi (jonli o'yinlar + tanlangan o'yin statistikasi).
Shuning uchun `--watch` ni 300 soniyadan kam qilmang. Bepul tarif joriy mavsum taqvimini
bermaydi, shuning uchun so'nggi natijalar ESPN'dan olinadi. Kalit bo'lmasa, `live` faqat
ESPN bilan ishlaydi. xG ni qo'lda ham kiritish mumkin:

```bash
python -m futbol live Sociedad "Real Madrid" --score 0-0 --minute 45 --xg 0.09-0.38 --red 0-0
```

**Reyting jadvallari:**

```bash
python -m futbol ratings --league E0              # Elo, hujum va himoya kuchi
python -m futbol ratings --top 20 --team Uzbekistan
python -m futbol leagues                          # 38 ta liga kodlari (E0, SP1, I1, D1, F1, ...)
```

**Modelni o'tmishda sinash (backtest):**

```bash
python -m futbol backtest --start 2022-01-01                 # terma jamoalar
python -m futbol backtest --league top5 --start 2022-07-01   # top-5 liga, bukmeker bilan
python -m futbol backtest --league E0 E1 --start 2023-07-01 --save natijalar.csv
```

### 5. Bashoratlar jurnali (modelga halol baho berish)

Backtest o'tmishda sinaydi, lekin modelga ishonishning eng ishonchli yo'li: bashoratni o'yindan
**oldin** yozib qo'yish va natija chiqqach solishtirish.

```bash
python -m futbol predict Arsenal Chelsea --save    # bashoratni data/predictions.csv ga yozadi
python -m futbol predict Barcelona "Real Madrid" --save
# ... o'yinlar o'ynalgach:
python -m futbol track
```

`track` ESPN'dan natijalarni yuklab, har bir bashoratni solishtiradi va to'g'ri topish foizi, log
loss va RPS'ni ko'rsatadi. 30 tadan ko'p o'yin to'planganda kalibrlash jadvali ham chiqadi
("model 60% desa, haqiqatda necha foiz chiqdi"). Bir hafta davomida 30-50 ta o'yinni jurnalga
yozish tavsiya etiladi.

### Ma'lumot manbalari

* Terma jamoalar: [martj42/international_results](https://github.com/martj42/international_results).
* Klub ligalari: [xgabora/Club-Football-Match-Data-2000-2025](https://github.com/xgabora/Club-Football-Match-Data-2000-2025).
  Bu [football-data.co.uk](https://www.football-data.co.uk/data.php) natijalari, zarbalari
  va bukmeker koeffitsiyentlari bitta faylga yig'ilgan versiyasi.
* Joriy mavsum va jonli hisob: football-data.co.uk (`update`) va ESPN'ning ochiq API'si
  (`update`, `live`). ESPN va football-data jamoa nomlari har xil, ular ikkala manbada bor
  o'yinlar (sana + hisob) bo'yicha avtomatik moslanadi.
* football-data.co.uk saytidan o'zingiz yuklab olgan mavsum fayllari ham ishlaydi:

```bash
python -m futbol backtest --files E0_2324.csv E0_2425.csv --start 2024-08-01
python -m futbol predict Arsenal Chelsea --files E0_2324.csv E0_2425.csv
```

## Algoritm qanday ishlaydi

1. **Elo reyting** (`futbol/elo.py`). Har bir jamoaning bitta kuch soni bor. Kuchli raqibni
   yutsangiz ko'p ball olasiz, kuchsizga yutqazsangiz ko'p yo'qotasiz. Jahon chempionati
   o'yini o'rtoqlik o'yinidan muhimroq, katta hisobdagi g'alaba ham ko'proq ball beradi.
   Reytinglar farqi o'tgan o'yinlarda o'qitilgan tartiblangan logistik regressiya orqali
   G'/D/M foizlariga aylantiriladi.

2. **Dixon-Coles Poisson modeli** (`futbol/poisson.py`). Har bir jamoaning *hujum kuchi* va
   *himoya kuchi* alohida baholanadi. Undan har ikki jamoa nechta gol urishi kutilishi, keyin
   har bir aniq hisob (0:0, 1:0, 2:1...) ehtimolligi chiqadi. Yaqindagi o'yinlar eskilaridan
   muhimroq hisoblanadi.

   Klub ligalarida model faqat gollarga emas, **zarbalarga** ham qaraydi. Gol tasodifiy
   bo'lishi mumkin, darvozaga zarbalar soni esa jamoa qanchalik ko'p imkoniyat yaratishini
   barqarorroq ko'rsatadi. Har bir zarba qiymati ma'lumotdan o'rganiladi (APLda darvozaga
   zarba ~0.27 gol, boshqa zarba atigi ~0.006 gol). Bu oddiy "taxminiy xG" haqiqiy gollar bilan
   60/40 nisbatda aralashtiriladi.

3. **Ansambl.** Ikki model o'rtachasi olinadi. Ular har xil xato qiladi, shuning uchun
   o'rtachasi ikkalasidan ham aniqroq.

4. **Backtest** (`futbol/backtest.py`). Model o'tmishda xuddi "jonli" ishlagandek sinaladi:
   faqat oldingi o'yinlarda qayta o'qitiladi (klublar uchun har hafta, terma jamoalar uchun
   har oy). Testlarda kelajakdagi natijalarni o'zgartirish o'tmishdagi bashoratlarga ta'sir
   qilmasligi alohida tekshiriladi. Har bir liga alohida modellanadi.

5. **Sozlamalarni halol tanlash.** Barcha parametrlar (zarbalar ulushi, eski o'yinlar qanchalik
   tez "unutiladi" va h.k.) test davridan OLDINGI yillarda tanlangan: klublar uchun
   2016-2021, terma jamoalar uchun 2018-2021. Yuqoridagi natijalar model sozlanayotganda
   ko'rmagan o'yinlarda olingan.

### Sinab ko'rilgan, lekin foyda bermagan g'oyalar

Professional tahlilda nima ishlamaganini bilish ham muhim:

* Ligaga yangi chiqqan jamoalarni boshidanoq kuchsizroq deb hisoblash (Elo va Dixon-Coles'da).
* Har mavsum boshida Elo reytinglarni liga o'rtachasiga yaqinlashtirish.
* Faqat zarbalarga tayanish (100% "taxminiy xG"). Gollar bilan aralashma yaxshiroq ishladi.

## Holat va keyingi qadamlar

**Tayyor:**

- [x] Natijalar bazasi: terma jamoalar (1872-hozir) va 38 klub ligasi (2000-hozir)
- [x] Elo, Dixon-Coles (gollar + zarbalar), ansambl, walk-forward backtest
- [x] Bukmeker bilan solishtirish va pul tikish simulyatsiyasi
- [x] Joriy mavsum natijalari (football-data.co.uk, ESPN), jamoa nomlarini avtomatik moslash
- [x] Jonli rejim: hisob va daqiqaga qarab ehtimolliklar (ESPN), haqiqiy xG va qizil kartochkalar (API-Football)
- [x] Bashoratlar jurnali va natijalar bilan solishtirish (`--save`, `track`)
- [x] 27 ta avtomatik test, jonli sinov hisobotlari

**Kelajakdagi yaxshilashlar** (model sifatini oshirish uchun eng muhimlari birinchi):

- [ ] **Tarkib va jarohatlar.** Asosiy o'yinchining yo'qligi ehtimollikni sezilarli o'zgartiradi
      (masalan, diskvalifikatsiya). Hozir model buni bilmaydi
- [ ] **Haqiqiy xG tarixi.** Zarba qayerdan va qanday berilganini hisobga oladi, oddiy zarbalar
      sonidan aniqroq (manbalar: Understat, FBref, StatsBomb Open Data)
- [ ] **Jonli modelni backtest qilish.** Buning uchun o'tgan o'yinlarning daqiqama-daqiqa
      ma'lumoti kerak, bizda hozir yo'q. Qizil kartochka ta'siri (30%) ham tekshirilmagan
- [ ] **O'yin oxirida gollar ko'payishi** jonli modelda hisobga olinmaydi (Chelsea o'yinida
      90'+4' va 90'+6' daqiqalarida ikkita gol bo'ldi)
- [ ] **Kontekst omillari.** Dam olish kunlari, safar masofasi, murabbiy almashinuvi, turnir motivatsiyasi
- [ ] **Mashinaviy o'rganish.** Yuqoridagi omillarni gradient boosting (LightGBM/XGBoost) bilan birlashtirish

## Professional futbol tahlilchisi bo'lish uchun nimalarni o'rganish kerak

1. **Ehtimollar nazariyasi va statistika:** Poisson taqsimoti, regressiya, kalibrlash, overfitting.
2. **Python:** `pandas`, `numpy`, `scipy`, `scikit-learn`, grafiklar uchun `matplotlib`.
3. **Futbol analitikasi tushunchalari:** xG, xA, PPDA, field tilt, progressive passes.
4. **Asosiy maqolalar:** Maher (1982), Dixon & Coles (1997) *"Modelling Association Football
   Scores and Inefficiencies in the Football Betting Market"*, Constantinou & Fenton (2012) RPS haqida.
5. **Ochiq ma'lumotlar bilan amaliyot:** StatsBomb Open Data (har bir zarba va pas koordinatalari bilan).
6. **Portfolio:** shu kabi loyihalarni GitHub'da yuritish va tahlillarni maqola qilib yozish.
   Klublar va analitika kompaniyalari aynan shuni ko'radi.

## Ogohlantirish

Bu loyiha o'rganish va futbolga qiziqish uchun. Bashoratlar ehtimollikdir, kafolat emas.
Bukmekerlar marja oladi, shuning uchun bukmekerdan doimiy yaxshi bo'lmagan model bilan pul
tikish uzoq muddatda zarar keltiradi.

## Tuzilma

```
futbol/
  data.py       ma'lumot yuklash (terma jamoalar, klub ligalari, football-data.co.uk fayllari)
  espn.py       ESPN: so'nggi natijalar, jonli hisob, jamoa nomlarini moslash
  live.py       o'yin davomidagi (jonli) ehtimolliklar, xG va qizil kartochka tuzatmalari
  apifootball.py  API-Football: jonli xG va kartochkalar
  tracker.py    bashoratlar jurnali va natijalar bilan solishtirish
  elo.py        Elo reyting va tartiblangan logit
  poisson.py    Dixon-Coles modeli (gollar + zarbalar)
  backtest.py   walk-forward sinov, hisobot, pul tikish simulyatsiyasi
  metrics.py    accuracy, log loss, Brier, RPS
  __main__.py   buyruq qatori
tests/          pytest testlari (python -m pytest)
reports/        jonli sinov hisobotlari
data/           yuklangan ma'lumotlar va bashoratlar jurnali (git'ga qo'shilmaydi)
```
