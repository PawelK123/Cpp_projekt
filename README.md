# Cpp_projekt
# Predykcja tabeli Ekstraklasy – C++

## Opis projektu

Projekt ma na celu przewidywanie liczby punktów oraz pozycji drużyn Ekstraklasy w sezonie 2026/27 przy wykorzystaniu modeli uczenia maszynowego zaimplementowanych w C++.

## Wykorzystane modele

- Linear Regression – regresja liniowa
- Ridge Regression – regresja z regularyzacją
- Random Forest – las losowy
- XGBoost – gradient boosting

## Dane

Modele wykorzystują dane historyczne zapisane w plikach CSV:

- GF – gole strzelone,
- GA – gole stracone,
- Possesion – posiadanie piłki,
- xG – oczekiwane gole,
- Pts – liczba punktów (zmienna przewidywana).

## Wyniki

Program generuje cztery niezależne tabele wynikowe, po jednej dla każdego modelu. Drużyny są sortowane malejąco według przewidywanej liczby punktów.

Do oceny skuteczności modeli wykorzystywane są metryki MAE oraz RMSE.

## Wymagania

- C++17
- Kompilator GCC (g++)

## Kompilacja

```bash
g++ -std=c++17 -O2 main.cpp LinearRegression.cpp RidgeRegression.cpp TreeModels.cpp -o projekt.exe
```

## Uruchomienie

```bash
./projekt.exe
```

Program automatycznie wczytuje dane, trenuje modele i wyświetla prognozowane tabele w terminalu.
