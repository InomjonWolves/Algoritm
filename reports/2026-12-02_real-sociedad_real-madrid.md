# Jonli sinov: Real Sociedad 0:4 Real Madrid

**La Liga, 2026-yil 2-dekabr, Reale Arena.** Algoritm o'yin davomida har 5 daqiqada ishga
tushirildi. Ma'lumot manbalari: ESPN (hisob, daqiqa, statistika) va API-Football (haqiqiy xG,
faqat tanaffusgacha: ikkinchi taymda hisob bloklangan). Model 30-noyabrgacha bo'lgan natijalarda
o'qitilgan.

## Natija

| Daqiqa | Voqea | Hisob |
|---|---|---|
| 51' | Real Madrid goli | 0:1 |
| 65' | Real Madrid goli (bosh bilan) | 0:2 |
| 71' | Real Madrid goli (jarima zarbasidan) | 0:3 |
| 76' | Real Madrid goli | 0:4 |

| | Real Sociedad | Real Madrid |
|---|---|---|
| Zarbalar (darvozaga) | 8 (3) | 16 (9) |
| Burchaklar | 4 | 12 |
| To'p nazorati | 44% | 56% |
| Haqiqiy xG, 1-taym | 0.09 | 0.38 |

## Bashorat qanday o'zgardi

| Vaqt | Hisob | Sociedad | Durang | Real Madrid |
|---|---|---|---|---|
| O'yin oldi | - | 19.4% | 22.8% | **57.8%** |
| 14' | 0:0 | 19.6% | 25.6% | 54.8% |
| 29' | 0:0 | 19.5% | 29.6% | 50.9% |
| Tanaffus | 0:0 | 18.7% | 35.8% | 45.4% |
| 47' (+ haqiqiy xG) | 0:0 | 17.1% | 40.2% | 42.7% |
| 53' | 0:1 | 3.3% | 14.6% | 82.1% |
| 68' | 0:2 | 0.2% | 1.7% | 98.1% |
| 73' | 0:3 | 0.0% | 0.1% | 99.9% |
| Yakun | 0:4 | 0% | 0% | 100% |

## Baho

**To'g'ri topildi**

* G'olib: o'yin oldidan Real Madridga 57.8% berilgan, bu eng yuqori ehtimollik edi.
* Keyingi gol: model har bir lahzada keyingi golni Real Madrid uradi deb hisobladi
  (59% dan 47% gacha, Sociedad uchun 23-31%). To'rtta golning to'rttasini ham Madrid urdi.

**Topilmadi**

* Hisob: o'yin oldidan 0:4 ehtimoli 2.85% edi, bu 11-o'rindagi variant. Eng ehtimollisi 0:1
  (11.4%) edi. Real Madrid kamida 4 ta gol urishiga 11%, kamida 4 gol farq bilan yutishiga
  5.9% ehtimol berilgan edi.
* Tanaffusda haqiqiy xG past bo'lgani (Madrid 0.38) uchun model durang tomonga siljidi. Ikkinchi
  taymda Madrid butunlay boshqacha o'ynadi: 25 daqiqada 4 gol, ulardan kamida ikkitasi standart
  holatlardan (bosh bilan va jarima zarbasidan), 12 ta burchak bo'ldi.

**Bozor bilan solishtirish (shu bitta o'yin)**

| | Real Madrid ehtimoli | Log loss (kichigi yaxshi) |
|---|---|---|
| Bizning model | 57.8% | 0.549 |
| Polymarket | ~69% | 0.371 |

Bozor Madridga ko'proq ishongan va haq chiqqan. Bitta o'yin modelni baholash uchun yetarli
emas: asosiy o'lchov 7180 ta o'yinlik backtest (README). Lekin bu holat backtestdagi xulosaga
mos: bozor bizda yo'q ma'lumotlarni (tarkiblar, shakl, murabbiy) hisobga oladi.

## Xulosalar va keyingi qadamlar

1. **Jonli modelni backtest qilish.** Bitta o'yin bo'yicha xG tuzatmasi to'g'ri yoki noto'g'ri
   deb aytib bo'lmaydi. Ko'p o'yinlarning daqiqama-daqiqa ma'lumotida tekshirish kerak.
2. **Standart holatlar.** Burchaklar soni (12:4) Madridning bosimini ko'rsatgan, xG esa buni
   to'liq aks ettirmagan. Burchaklarni jonli signal sifatida sinab ko'rish mumkin.
3. **Taymlar orasidagi o'zgarish.** Murabbiy tanaffusda taktikani o'zgartirishi mumkin. Model
   ikkinchi taymni birinchisining davomi deb hisoblaydi.
4. **API-Football.** Hisob ikkinchi taymda bloklandi, shundan keyin algoritm avtomatik ravishda
   faqat ESPN bilan ishlashga o'tdi.
