#pragma once

#include <string>
#include <vector>

// Wiersze = obserwacje (np. drużyna w sezonie), kolumny = cechy.
using Matrix = std::vector<std::vector<double>>;

// Regresja liniowa metodą najmniejszych kwadratów (bez regularyzacji).
//   y = intercept + w1*x1 + ... + wp*xp
// Liczona na cechach standaryzowanych (średnia 0, odchylenie 1), więc
// współczynniki można porównywać między sobą.
//
// Uwaga: cechy nie mogą być liniowo zależne. Np. wygrane + remisy + porażki = mecze,
// więc wszystkich trzech naraz podać nie można (fit rzuci wyjątek) - pomiń porażki.
class LinearRegression {
public:
    void fit(const Matrix& features, const std::vector<double>& targets);
    double predict(const std::vector<double>& featureRow) const;
    std::vector<double> predictAll(const Matrix& features) const;

    double intercept() const { return intercept_; }
    const std::vector<double>& standardizedCoefficients() const { return coefficients_; }
    void printCoefficients(const std::vector<std::string>& featureNames) const;

private:
    std::vector<double> featureMeans_;
    std::vector<double> featureStdDevs_;
    std::vector<double> coefficients_;
    double intercept_ = 0.0;
};

// Wspólne narzędzia, używane też przez RidgeRegression.
namespace linear_algebra {
// Rozwiązuje A x = b eliminacją Gaussa; rzuca wyjątek, gdy macierz jest osobliwa.
std::vector<double> solveLinearSystem(Matrix systemMatrix, std::vector<double> rightHandSide);
}  // namespace linear_algebra
