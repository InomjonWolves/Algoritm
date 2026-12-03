# Jonli sinov: Chelsea 2:1 Crystal Palace

**Premier liga, 2026-yil 2-dekabr.** Model 1-dekabrgacha bo'lgan natijalarda o'qitilgan.
Ma'lumot manbai: ESPN. API-Football hisobi o'sha paytda bloklangan edi, shuning uchun haqiqiy
xG yo'q.

**Halol eslatma:** bu bashorat o'yin boshlanganidan keyin (28-daqiqada, hisob 0:0 paytida)
so'ralgan. O'yin oldi ehtimolliklari model ma'lumotidan hisoblangan, ya'ni o'yin hodisalariga
bog'liq emas, lekin bashorat oldindan jurnalga yozilmagan. Buning uchun keyin `predict --save`
va `track` buyruqlari qo'shildi.

## Natija

| Daqiqa | Voqea |
|---|---|
| 49' | Gol |
| 90'+4' | Gol |
| 90'+6' | Gol |

Yakuniy hisob **Chelsea 2:1 Crystal Palace**. ESPN ma'lumotida gollarni kim urgani ko'rsatilmagan,
shuning uchun gollar tartibini yozmadim.

| | Chelsea | Crystal Palace |
|---|---|---|
| Zarbalar (darvozaga) | 24 (10) | 9 (2) |
| Burchaklar | 12 | 1 |
| To'p nazorati | 73% | 27% |

## Bashorat

| Vaqt | Hisob | Chelsea | Durang | Crystal Palace |
|---|---|---|---|---|
| O'yin oldi | - | **55.9%** | 23.0% | 21.1% |
| 28' | 0:0 | 49.8% | 29.3% | 20.9% |
| 34' | 0:0 | 48.0% | 31.2% | 20.7% |

Eng ehtimolli yakuniy hisoblar (o'yin oldi): 1:1 (10.9%), 1:0 (10.7%), **2:1 (9.9%)**, 2:0 (9.7%).
Kuzatuv 39-daqiqadan keyin to'xtab qolgan (sessiya uzilgan), shuning uchun keyingi daqiqalar
yozilmagan.

## Baho

* **G'olib to'g'ri topildi:** Chelsea eng yuqori ehtimollikka ega edi (55.9%).
* **Yakuniy hisob:** eng ehtimolli variant (1:1 yoki 1:0) emas edi, lekin haqiqiy hisob 2:1 uchinchi
  o'rinda turgan edi (9.9%). Bunday jadvalda eng ehtimolli hisobning o'zi ham atigi ~11%
  bo'ladi, shuning uchun aniq hisobni topish tasodifga yaqin.
* **Ko'rsatkichlar (shu bitta o'yin):** log loss 0.581, RPS 0.119.
* **Statistikaning yakuniy ko'rsatkichi:** Chelsea 24 ta zarba va 10 ta darvozaga zarba bilan
  to'liq ustun keldi, model ham uni favorit deb hisoblagan edi. O'yin oxirida esa 90'+4' va 90'+6'
  daqiqalarida ikkita gol bo'ldi. Hozirgi jonli model o'yin oxirida gollar ko'payishini
  hisobga olmaydi.
