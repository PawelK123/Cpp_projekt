#pragma once

#include <string>
#include <vector>


using Matrix = std::vector<std::vector<double>>;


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


namespace linear_algebra {

std::vector<double> solveLinearSystem(Matrix systemMatrix, std::vector<double> rightHandSide);
} 
