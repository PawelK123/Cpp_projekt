#pragma once

#include <string>
#include <vector>

#include "LinearRegression.h"  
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
