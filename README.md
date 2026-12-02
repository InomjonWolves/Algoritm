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

2022-yil yanvaridan 2026-yil noyabrigacha bo'lgan 5246 ta terma jamoalar o'yinida tekshirildi.
Har bir o'yinni bashorat qilishda model faqat o'sha kungacha bo'lgan ma'lumotni ko'rgan.

| Model | To'g'ri topdi | Log loss | RPS |
|---|---|---|---|
| Bazaviy (faqat natijalar chastotasi) | 47.9% | 1.049 | 0.229 |
| Elo reyting | 60.5% | 0.873 | 0.172 |
| Dixon-Coles Poisson | 60.7% | 0.864 | 0.169 |
| **Ansambl (Elo + Dixon-Coles)** | **60.7%** | **0.860** | **0.168** |

Faqat rasmiy o'yinlarda (o'rtoqlik o'yinlarisiz) ansambl 61.5% ni to'g'ri topgan.
Log loss va RPS qanchalik kichik bo'lsa, ehtimolliklar shunchalik aniq.

## O'rnatish va ishlatish

```bash
pip install -r requirements.txt

python -m futbol download                      # 1872-yildan beri ~50 000 ta xalqaro o'yin
python -m futbol predict Uzbekistan Iran       # Uzbekistan uyida
python -m futbol predict Spain Argentina --neutral
python -m futbol ratings --top 20 --team Uzbekistan
python -m futbol backtest --start 2022-01-01   # modelni o'tmishda sinash
```

Namuna:

```
Uzbekistan - Iran  (Uzbekistan uyida)
Elo reyting: 1750 vs 1868
Kutilayotgan gollar (xG): 1.09 - 1.45

                               G`alaba    Durang  Mag`lub.
Elo                              32.3%     31.4%     36.3%
Dixon-Coles                      27.8%     27.5%     44.7%
Ansambl (yakuniy)                30.0%     29.5%     40.5%

Bashorat: Iran g'alabasi (40.5%)
Eng ehtimolli hisoblar: 1:1 (13.1%), 0:1 (10.7%), 1:2 (9.0%), 0:0 (8.5%), 0:2 (8.3%)
```

### Klub ligalari (APL, La Liga, Seriya A...)

[football-data.co.uk](https://www.football-data.co.uk/data.php) saytidan mavsum CSV
fayllarini yuklab oling (masalan APL 2024/25: `mmz4281/2425/E0.csv`). Bu fayllarda bukmeker
koeffitsiyentlari ham bor, shuning uchun model avtomatik ravishda bukmeker bilan solishtiriladi.

```bash
python -m futbol backtest --club data/E0_2223.csv data/E0_2324.csv data/E0_2425.csv --start 2024-08-01
python -m futbol predict Arsenal Chelsea --club data/E0_*.csv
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

3. **Ansambl.** Ikki model o'rtachasi olinadi. Ular har xil xato qiladi, shuning uchun
   o'rtachasi ikkalasidan ham aniqroq.

4. **Backtest** (`futbol/backtest.py`). Model o'tmishda xuddi "jonli" ishlagandek sinaladi:
   har 30 kunda faqat oldingi o'yinlarda qayta o'qitiladi. Testlarda kelajakdagi natijalarni
   o'zgartirish o'tmishdagi bashoratlarga ta'sir qilmasligi alohida tekshiriladi.

## Keyingi qadamlar (yo'l xaritasi)

Model qanchalik yaxshilanishi asosan **ma'lumot sifatiga** bog'liq.

- [x] Natijalar bazasi, Elo, Dixon-Coles, ansambl, backtest
- [ ] **Bukmeker bilan solishtirish.** Klub ligalarida bukmeker eng kuchli raqib. Unga
      yaqinlashish professional darajani bildiradi
- [ ] **xG (kutilgan gollar) ma'lumoti.** Haqiqiy gollardan ko'ra jamoa kuchini yaxshiroq
      ko'rsatadi (manbalar: Understat, FBref, StatsBomb Open Data)
- [ ] **Tarkib va jarohatlar.** Asosiy o'yinchining yo'qligi ehtimollikni sezilarli o'zgartiradi
- [ ] **Kontekst omillari.** Dam olish kunlari, safar masofasi, murabbiy almashinuvi, turnir motivatsiyasi
- [ ] **Mashinaviy o'rganish.** Yuqoridagi omillarni gradient boosting (LightGBM/XGBoost)
      bilan birlashtirish
- [ ] **Jonli kuzatuv.** Har hafta o'yindan oldin bashorat qilib yozib qo'yish va keyin
      natija bilan solishtirish. Bu modelga ishonish uchun eng halol yo'l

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
  data.py       ma'lumot yuklash (xalqaro baza va football-data.co.uk)
  elo.py        Elo reyting va tartiblangan logit
  poisson.py    Dixon-Coles modeli
  backtest.py   walk-forward sinov va hisobot
  metrics.py    accuracy, log loss, Brier, RPS
  __main__.py   buyruq qatori
tests/          pytest testlari (python -m pytest)
```

Ma'lumot manbai: [martj42/international_results](https://github.com/martj42/international_results).
