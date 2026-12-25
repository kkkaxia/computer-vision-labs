<a id="readme-top"></a>

<p align="right"><a href="README.md">English</a> | <b>Polski</b></p>

<img src="docs/banner.png" alt="Baner z tytułem i zdjęciem ulicy, na którym sieć zaznaczyła autobusy, samochody i osobę" width="100%">

[![CI](https://img.shields.io/github/actions/workflow/status/kkkaxia/computer-vision-labs/ci.yml?style=for-the-badge&label=testy&color=1e2648)](https://github.com/kkkaxia/computer-vision-labs/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-1e2648?style=for-the-badge)
[![Licencja: MIT](https://img.shields.io/badge/licencja-MIT-b5470f?style=for-the-badge)](LICENSE)

# Laboratoria z wizji komputerowej

Dziesięć laboratoriów, od pojedynczych pikseli do detekcji obiektów. Każde porównuje wynik ze znaną odpowiedzią: nieuszkodzonym zdjęciem,
oznaczonymi obiektami, policzonymi monetami albo zmierzoną głębią.

[Laboratoria](#laboratoria) | [Detekcja](#detekcja-wybór-progu) | [Znalezione błędy](#błędy-znalezione-przy-przepisywaniu) | [Uruchomienie](#uruchomienie) | [Struktura](#struktura)

## Laboratoria

Opisy laboratoriów są po angielsku.

<table>
<tr>
<td width="50%"><a href="labs/01_pixels/README.md"><img src="docs/cards/01_pixels.jpg" alt="Zdjęcie filiżanki, w prawej połowie zamienione kanały czerwony i niebieski" width="100%"></a><br><b><a href="labs/01_pixels/README.md">1. Piksele</a></b><br>Kanały, wycinanie, skala szarości. Zła kolejność kanałów nie daje żadnego komunikatu o błędzie.</td>
<td width="50%"><a href="labs/02_intensity/README.md"><img src="docs/cards/02_intensity.jpg" alt="Zamglone zdjęcie filiżanki, prawa połowa po wyrównaniu histogramu" width="100%"></a><br><b><a href="labs/02_intensity/README.md">2. Jasność i kontrast</a></b><br>Po wyrównaniu histogramu zamglone zdjęcie ma 242 poziomy jasności zamiast 58.</td>
</tr>
<tr>
<td><a href="labs/03_filters/README.md"><img src="docs/cards/03_filters.jpg" alt="Zaszumione zdjęcie filiżanki, prawa połowa po filtrze medianowym" width="100%"></a><br><b><a href="labs/03_filters/README.md">3. Filtry</a></b><br>Do 20% uszkodzonych pikseli najlepsza jest mediana 3x3, powyżej mediana 5x5.</td>
<td><a href="labs/04_keypoints/README.md"><img src="docs/cards/04_keypoints.jpg" alt="Linie łączące pasujące punkty zdjęcia i jego obróconej kopii" width="100%"></a><br><b><a href="labs/04_keypoints/README.md">4. Punkty kluczowe</a></b><br>ORB: po obrocie o 30 stopni poprawnych jest 93% dopasowań, a gdy kopia jest też 2,5 raza mniejsza, 59%.</td>
</tr>
<tr>
<td><a href="labs/05_shapes/README.md"><img src="docs/cards/05_shapes.jpg" alt="Zaszumiona plansza z trójkątami, prostokątami, kwadratem i kołem, każda figura podpisana" width="100%"></a><br><b><a href="labs/05_shapes/README.md">5. Kształty i tekstury</a></b><br>Sześćset losowych figur rozpoznanych poprawnie, także przy 10% uszkodzonych pikseli.</td>
<td><a href="labs/06_edges/README.md"><img src="docs/cards/06_edges.jpg" alt="Starożytne monety zaznaczone okręgami z transformaty Hougha" width="100%"></a><br><b><a href="labs/06_edges/README.md">6. Krawędzie i transformata Hougha</a></b><br>Wszystkie 24 monety mimo nierównego światła. Jeden próg dla całego zdjęcia daje 22 obiekty.</td>
</tr>
<tr>
<td><a href="labs/08_cutout/README.md"><img src="docs/cards/08_cutout.jpg" alt="Motocykl w garażu, prawa połowa jako mapa głębi" width="100%"></a><br><b><a href="labs/08_cutout/README.md">8. Wycinanie tła i głębia</a></b><br>Głębia oszacowana z jednego zdjęcia zgadza się z pomiarem z dwóch kamer: korelacja rang 0,97.</td>
<td><a href="labs/09_classification/README.md"><img src="docs/cards/09_classification.jpg" alt="Odsetek rozpoznanych zdjęć dla dziesięciu rodzajów ubrań" width="100%"></a><br><b><a href="labs/09_classification/README.md">9. Klasyfikacja</a></b><br>Mała sieć konwolucyjna ma 90,6% na zbiorze testowym, gęsta 87,6%. Najtrudniejsze są koszule.</td>
</tr>
<tr>
<td><a href="labs/10_detection/README.md"><img src="docs/cards/10_detection.jpg" alt="Ulica z ramkami wokół autobusów, samochodów i osoby" width="100%"></a><br><b><a href="labs/10_detection/README.md">10. Detekcja obiektów</a></b><br>YOLOX bez gotowej biblioteki do detekcji: odczyt ramek, IoU, usuwanie duplikatów (NMS) i AP są w tym kodzie.</td>
<td><a href="labs/11_overfitting/README.md"><img src="docs/cards/11_overfitting.jpg" alt="Dokładność na zdjęciach uczących i nowych dla 1000 i 4000 zdjęć" width="100%"></a><br><b><a href="labs/11_overfitting/README.md">11. Przeuczenie</a></b><br>Cztery razy więcej zdjęć daje 4,1 punktu, więcej niż dropout, L2 czy wczesne zatrzymanie.</td>
</tr>
</table>

Laboratorium 7 było pisemnym planem projektu, więc nie ma kodu.

## Detekcja: wybór progu

Detektor podaje pewność każdej ramki. Próg zależy od tego, która pomyłka kosztuje więcej, dlatego oba rodzaje pomyłek są policzone
na 300 oznaczonych zdjęciach, na których są 2193 osoby i samochody.

<img src="labs/10_detection/figure.png" alt="Ulica z wykrytymi obiektami oraz krzywe precyzji i czułości sieci YOLOX-nano i YOLOX-s z progami 0,05, 0,25 i 0,7" width="100%">

Przy progu 0,25 YOLOX-s znajduje 66% obiektów, a 74% jej ramek jest poprawnych. Przy progu 0,7 poprawne są prawie wszystkie ramki (96%), ale
sieć pomija 60% obiektów. Szczegóły są na [stronie laboratorium 10](labs/10_detection/README.md).

Notatnik [`notebooks/tour.ipynb`](notebooks/tour.ipynb) prowadzi przez jedno zdjęcie, od surowego wyniku sieci do ramek. Na ulicy oznaczono dziesięć
osób i samochodów i tyle samo zgłasza sieć, ale dwie jej ramki są błędne, a dwa obiekty zostały pominięte.

<img src="labs/10_detection/threshold.gif" alt="Animacja: próg rośnie od 0,02 do 0,90, na zdjęciu ulicy znikają ramki i zmieniają się liczby obiektów poprawnych, błędnych i pominiętych" width="100%">

To samo zdjęcie przy rosnącym progu. Przy 0,02 błędnych jest osiem z szesnastu ramek. Przy 0,9 nie ma już żadnej błędnej, ale sieć pomija dziewięć
z dziesięciu obiektów. Autobus nie jest liczony, bo oznaczenia obejmują tylko osoby i samochody.

## Błędy znalezione przy przepisywaniu

Pierwsze wersje były notatnikami, w których wystarczało, że obraz wygląda dobrze. Dopiero pomiary pokazały, czego nie było widać.

| Lab | Błąd | Skutek | Teraz |
|---|---|---|---|
| 2 | `convertScaleAbs` z ujemnym przesunięciem | 45% pikseli błędnych, ciemne miejsca rozjaśnione | wynik jest obcinany do zakresu dopiero na końcu |
| 4 | liczenie wszystkich dopasowań | przy skali 0,4 cztery na dziesięć były błędne | każde dopasowanie sprawdzane ze znanym przekształceniem |
| 5 | proporcje boków z prostej ramki | obrócone prostokąty uznane za kwadraty, dokładność 97% | obrócony prostokąt, 100% |
| 6 | kształt tablicy z OpenCV 4 | skrypt zatrzymywał się w OpenCV 5 | działa w obu wersjach |

## Uruchomienie

```bash
git clone https://github.com/kkkaxia/computer-vision-labs.git
cd computer-vision-labs
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python labs/06_edges/run.py
```

Każde laboratorium ma własny skrypt `run.py`, który zapisuje obok siebie `figure.png` i `results.json`. Laboratoria 1-6 nie potrzebują niczego
więcej. Laboratoria 8 i 10 raz pobierają gotowe sieci. Laboratoria 9 i 11 uczą sieci od zera i wymagają `pip install -e ".[train]"` (TensorFlow).

Testy: `pytest`. Uruchamiają laboratoria 1-6 od nowa, porównują liczby z zapisanymi i sprawdzają liczby w tym pliku oraz w tabelach na stronach
laboratoriów. Notatnik uruchamia `pytest --nbmake notebooks`. Za pierwszym razem pobierane są dwie małe sieci i YOLOX-s, razem 44 MB.

## Struktura

```text
labs/            osobny folder na każde laboratorium: opis, skrypt, rysunek, liczby
notebooks/       tour.ipynb, detekcja na jednym zdjęciu krok po kroku
src/cvlabs/
  pixels.py, intensity.py, geometry.py, filters.py, morphology.py
  keypoints.py   narożniki, ORB, dopasowanie
  shapes.py, textures.py, synthetic.py
  edges.py       Canny, transformata Hougha
  matting.py     maski, fotomontaż, głębia, efekt portretowy
  detection.py   YOLOX, IoU, NMS, precyzja i czułość
  fashion.py     sieci dla Fashion-MNIST
  weights.py     pobiera sieci i sprawdza sumy kontrolne
data/            dwa zdjęcia, oznaczenia obiektów, źródła i licencje
tests/           obrazy i ramki ze znanymi odpowiedziami, liczby w tekstach
```

## Ograniczenia

- Sieci w laboratoriach 8 i 10 są gotowe. Projekt ich używa i mierzy ich wyniki, ale ich nie uczy.
- Ocena w laboratorium 10 obejmuje tylko zdjęcia z co najmniej jednym samochodem, więc jej AP nie można porównywać z oficjalną tabelą COCO.
- Reguły w laboratorium 5 znają cztery figury i zakładają ciemne obiekty na jasnym tle.

## O projekcie

Zadania z przedmiotu Computer Vision na Politechnice Lubelskiej, semestr zimowy 2026/2027. Pierwsze notatniki są
w [historii repozytorium](https://github.com/kkkaxia/computer-vision-labs/commits/main), kod został przepisany w grudniu 2026. Zdjęcia i ich licencje
opisuje [`data/README.md`](data/README.md).

Kontakt: [mail@kkkaxia.com](mailto:mail@kkkaxia.com), [LinkedIn](https://www.linkedin.com/in/kateryna-zinchuk-951a0134a)

<p align="right">(<a href="#readme-top">do góry</a>)</p>
