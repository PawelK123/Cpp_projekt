#include "LinearRegression.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace linear_algebra {

std::vector<double> solveLinearSystem(Matrix systemMatrix, std::vector<double> rightHandSide) {
    const size_t size = rightHandSide.size();
    for (size_t pivot = 0; pivot < size; ++pivot) {
        // Częściowy wybór elementu głównego - największy co do modułu w kolumnie.
        size_t bestRow = pivot;
        for (size_t row = pivot + 1; row < size; ++row) {
            if (std::abs(systemMatrix[row][pivot]) > std::abs(systemMatrix[bestRow][pivot])) bestRow = row;
        }
        if (std::abs(systemMatrix[bestRow][pivot]) < 1e-10) {
            throw std::runtime_error("Macierz osobliwa - cechy sa liniowo zalezne "
                                     "(usun zbedna ceche albo uzyj RidgeRegression)");
        }
        std::swap(systemMatrix[pivot], systemMatrix[bestRow]);
        std::swap(rightHandSide[pivot], rightHandSide[bestRow]);

        for (size_t row = pivot + 1; row < size; ++row) {
            const double factor = systemMatrix[row][pivot] / systemMatrix[pivot][pivot];
            for (size_t column = pivot; column < size; ++column) {
                systemMatrix[row][column] -= factor * systemMatrix[pivot][column];
            }
            rightHandSide[row] -= factor * rightHandSide[pivot];
        }
    }

    // Podstawianie wsteczne.
    std::vector<double> solution(size);
    for (size_t row = size; row-- > 0;) {
        double sum = rightHandSide[row];
        for (size_t column = row + 1; column < size; ++column) sum -= systemMatrix[row][column] * solution[column];
        solution[row] = sum / systemMatrix[row][row];
    }
    return solution;
}

}  // namespace linear_algebra

void LinearRegression::fit(const Matrix& features, const std::vector<double>& targets) {
    if (features.empty() || features.size() != targets.size()) {
        throw std::runtime_error("LinearRegression: liczba wierszy cech i celow musi byc rowna i > 0");
    }
    const size_t sampleCount = features.size();
    const size_t featureCount = features[0].size();
    if (sampleCount <= featureCount) {
        throw std::runtime_error("LinearRegression: za malo obserwacji na tyle cech - uzyj RidgeRegression");
    }

    // 1. Średnie i odchylenia standardowe cech.
    featureMeans_.assign(featureCount, 0.0);
    featureStdDevs_.assign(featureCount, 0.0);
    for (const auto& row : features) {
        for (size_t feature = 0; feature < featureCount; ++feature) featureMeans_[feature] += row[feature] / sampleCount;
    }
    for (const auto& row : features) {
        for (size_t feature = 0; feature < featureCount; ++feature) {
            const double deviation = row[feature] - featureMeans_[feature];
            featureStdDevs_[feature] += deviation * deviation / sampleCount;
        }
    }
    for (size_t feature = 0; feature < featureCount; ++feature) {
        featureStdDevs_[feature] = std::sqrt(featureStdDevs_[feature]);
        if (featureStdDevs_[feature] < 1e-12) {
            throw std::runtime_error("LinearRegression: cecha nr " + std::to_string(feature) + " jest stala");
        }
    }

    // 2. Wyraz wolny = średnia celu (cechy po standaryzacji mają średnią 0).
    intercept_ = 0.0;
    for (double target : targets) intercept_ += target / sampleCount;

    // 3. Równania normalne: (X^T X) w = X^T (y - mean(y)).
    Matrix normalMatrix(featureCount, std::vector<double>(featureCount, 0.0));
    std::vector<double> rightHandSide(featureCount, 0.0);
    std::vector<double> standardizedRow(featureCount);
    for (size_t sample = 0; sample < sampleCount; ++sample) {
        for (size_t feature = 0; feature < featureCount; ++feature) {
            standardizedRow[feature] = (features[sample][feature] - featureMeans_[feature]) / featureStdDevs_[feature];
        }
        const double centeredTarget = targets[sample] - intercept_;
        for (size_t row = 0; row < featureCount; ++row) {
            rightHandSide[row] += standardizedRow[row] * centeredTarget;
            for (size_t column = 0; column < featureCount; ++column) {
                normalMatrix[row][column] += standardizedRow[row] * standardizedRow[column];
            }
        }
    }

    // 4. Rozwiązanie układu.
    coefficients_ = linear_algebra::solveLinearSystem(normalMatrix, rightHandSide);
}

double LinearRegression::predict(const std::vector<double>& featureRow) const {
    double prediction = intercept_;
    for (size_t feature = 0; feature < coefficients_.size(); ++feature) {
        prediction += coefficients_[feature] * (featureRow[feature] - featureMeans_[feature]) / featureStdDevs_[feature];
    }
    return prediction;
}

std::vector<double> LinearRegression::predictAll(const Matrix& features) const {
    std::vector<double> predictions;
    predictions.reserve(features.size());
    for (const auto& row : features) predictions.push_back(predict(row));
    return predictions;
}

void LinearRegression::printCoefficients(const std::vector<std::string>& featureNames) const {
    std::cout << "Regresja liniowa - wyraz wolny: " << std::fixed << std::setprecision(4) << intercept_ << "\n";
    for (size_t feature = 0; feature < coefficients_.size(); ++feature) {
        const std::string name = feature < featureNames.size() ? featureNames[feature] : "x" + std::to_string(feature);
        std::cout << "  " << std::left << std::setw(30) << name << std::right << std::setw(10)
                  << coefficients_[feature] << "\n";
    }
}
