#pragma once

#include <string>
#include <vector>

#include "LinearRegression.h"  // Matrix, linear_algebra::solveLinearSystem

// Regresja liniowa z regularyzacją ridge (L2).
//   minimalizujemy: suma((y - Xw)^2) + lambda * suma(w^2)
//   rozwiązanie:    w = (X^T X + lambda * I)^(-1) X^T (y - mean(y))
// Kara zmniejsza współczynniki i stabilizuje model, gdy cechy są skorelowane
// (np. gole i xG) albo danych jest mało. Wyraz wolny nie jest karany.
// lambda = 0 daje dokładnie zwykłą regresję liniową.
class RidgeRegression {
public:
    explicit RidgeRegression(double ridgeLambda);

    void fit(const Matrix& features, const std::vector<double>& targets);
    double predict(const std::vector<double>& featureRow) const;
    std::vector<double> predictAll(const Matrix& features) const;

    double ridgeLambda() const { return ridgeLambda_; }
    double intercept() const { return intercept_; }
    const std::vector<double>& standardizedCoefficients() const { return coefficients_; }
    void printCoefficients(const std::vector<std::string>& featureNames) const;

    // Wybiera lambdę z listy k-krotną walidacją krzyżową (najmniejszy średni błąd MAE).
    static double chooseBestLambda(const Matrix& features, const std::vector<double>& targets,
                                   const std::vector<double>& candidateLambdas, int foldCount = 5,
                                   unsigned randomSeed = 42);

private:
    double ridgeLambda_;
    std::vector<double> featureMeans_;
    std::vector<double> featureStdDevs_;
    std::vector<double> coefficients_;
    double intercept_ = 0.0;
};
