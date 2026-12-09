#include "RidgeRegression.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

RidgeRegression::RidgeRegression(double ridgeLambda) : ridgeLambda_(ridgeLambda) {
    if (ridgeLambda_ < 0.0) throw std::runtime_error("RidgeRegression: lambda nie moze byc ujemna");
}

void RidgeRegression::fit(const Matrix& features, const std::vector<double>& targets) {
    if (features.empty() || features.size() != targets.size()) {
        throw std::runtime_error("RidgeRegression: liczba wierszy cech i celow musi byc rowna i > 0");
    }
    const size_t sampleCount = features.size();
    const size_t featureCount = features[0].size();

    // 1. Standaryzacja - konieczna, żeby kara działała jednakowo na wszystkie cechy.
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
        // Cecha stała: po wycentrowaniu same zera, ridge nada jej współczynnik 0.
        if (featureStdDevs_[feature] < 1e-12) featureStdDevs_[feature] = 1.0;
    }

    // 2. Wyraz wolny = średnia celu (niekarany).
    intercept_ = 0.0;
    for (double target : targets) intercept_ += target / sampleCount;

    // 3. Równania normalne z karą: (X^T X + lambda I) w = X^T (y - mean(y)).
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
    for (size_t diagonal = 0; diagonal < featureCount; ++diagonal) {
        normalMatrix[diagonal][diagonal] += ridgeLambda_;  // jedyna różnica względem zwykłej regresji
    }

    // 4. Rozwiązanie układu (dla lambda > 0 macierz jest zawsze odwracalna).
    coefficients_ = linear_algebra::solveLinearSystem(normalMatrix, rightHandSide);
}

double RidgeRegression::predict(const std::vector<double>& featureRow) const {
    double prediction = intercept_;
    for (size_t feature = 0; feature < coefficients_.size(); ++feature) {
        prediction += coefficients_[feature] * (featureRow[feature] - featureMeans_[feature]) / featureStdDevs_[feature];
    }
    return prediction;
}

std::vector<double> RidgeRegression::predictAll(const Matrix& features) const {
    std::vector<double> predictions;
    predictions.reserve(features.size());
    for (const auto& row : features) predictions.push_back(predict(row));
    return predictions;
}

void RidgeRegression::printCoefficients(const std::vector<std::string>& featureNames) const {
    std::cout << "Ridge (lambda = " << ridgeLambda_ << ") - wyraz wolny: " << std::fixed << std::setprecision(4)
              << intercept_ << "\n";
    for (size_t feature = 0; feature < coefficients_.size(); ++feature) {
        const std::string name = feature < featureNames.size() ? featureNames[feature] : "x" + std::to_string(feature);
        std::cout << "  " << std::left << std::setw(30) << name << std::right << std::setw(10)
                  << coefficients_[feature] << "\n";
    }
}

double RidgeRegression::chooseBestLambda(const Matrix& features, const std::vector<double>& targets,
                                         const std::vector<double>& candidateLambdas, int foldCount,
                                         unsigned randomSeed) {
    if (candidateLambdas.empty()) throw std::runtime_error("RidgeRegression: pusta lista lambd");
    const int sampleCount = static_cast<int>(features.size());
    foldCount = std::clamp(foldCount, 2, sampleCount);

    // Losowy przydział obserwacji do foldów (ten sam dla każdej lambdy).
    std::vector<int> shuffledRows(sampleCount);
    std::iota(shuffledRows.begin(), shuffledRows.end(), 0);
    std::mt19937 randomGenerator(randomSeed);
    std::shuffle(shuffledRows.begin(), shuffledRows.end(), randomGenerator);

    double bestLambda = candidateLambdas.front();
    double bestError = std::numeric_limits<double>::max();
    for (double lambda : candidateLambdas) {
        double absoluteErrorSum = 0.0;
        for (int fold = 0; fold < foldCount; ++fold) {
            Matrix trainFeatures, validationFeatures;
            std::vector<double> trainTargets, validationTargets;
            for (int position = 0; position < sampleCount; ++position) {
                const int row = shuffledRows[position];
                if (position % foldCount == fold) {
                    validationFeatures.push_back(features[row]);
                    validationTargets.push_back(targets[row]);
                } else {
                    trainFeatures.push_back(features[row]);
                    trainTargets.push_back(targets[row]);
                }
            }
            RidgeRegression model(lambda);
            model.fit(trainFeatures, trainTargets);
            for (size_t index = 0; index < validationFeatures.size(); ++index) {
                absoluteErrorSum += std::abs(model.predict(validationFeatures[index]) - validationTargets[index]);
            }
        }
        const double meanAbsoluteError = absoluteErrorSum / sampleCount;
        std::cout << "  CV: lambda = " << std::setw(8) << lambda << "  MAE = " << std::fixed
                  << std::setprecision(4) << meanAbsoluteError << "\n";
        if (meanAbsoluteError < bestError) {
            bestError = meanAbsoluteError;
            bestLambda = lambda;
        }
    }
    return bestLambda;
}
