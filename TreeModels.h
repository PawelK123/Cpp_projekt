#pragma once

#include <random>
#include <string>
#include <vector>

#include "LinearRegression.h"  // Matrix

// ======================= Drzewo regresyjne =======================
// Wspólny element lasu losowego i XGBoost.
// Zysk z podziału węzła (jak w XGBoost dla błędu kwadratowego):
//   zysk = G_L^2/(n_L + lambda) + G_R^2/(n_R + lambda) - G^2/(n + lambda),
// gdzie G = suma celów w węźle. Dla lambda = 0 to spadek sumy kwadratów błędów.
struct TreeParams {
    int maxDepth = 4;
    int minSamplesLeaf = 5;
    int featuresPerSplit = 0;    // 0 = sprawdzaj wszystkie cechy
    double leafL2Penalty = 0.0;  // lambda z XGBoost; 0 = wartość liścia to średnia
    double minSplitGain = 0.0;   // gamma z XGBoost
};

class RegressionTree {
public:
    explicit RegressionTree(TreeParams params) : params_(params) {}
    void fit(const Matrix& features, const std::vector<double>& targets,
             std::vector<int> rowIndices, std::mt19937& randomGenerator);
    double predict(const std::vector<double>& featureRow) const;
    const std::vector<double>& gainByFeature() const { return gainByFeature_; }

private:
    struct Node {
        bool isLeaf = true;
        int featureIndex = -1;
        double threshold = 0.0;
        int leftChild = -1;
        int rightChild = -1;
        double value = 0.0;
    };
    int buildNode(const Matrix& features, const std::vector<double>& targets,
                  std::vector<int>& rowIndices, int depth, std::mt19937& randomGenerator);
    double scoreOf(double targetSum, size_t count) const;

    TreeParams params_;
    std::vector<Node> nodes_;
    std::vector<double> gainByFeature_;
};

// ======================= Las losowy =======================
// Każde drzewo: próbka bootstrap (losowanie ze zwracaniem) + losowy podzbiór cech
// w każdym węźle. Predykcja = średnia ze wszystkich drzew.
struct RandomForestParams {
    int treeCount = 500;
    TreeParams treeParams{8, 5, 0, 0.0, 0.0};  // featuresPerSplit = 0 -> liczba cech / 3
    unsigned randomSeed = 42;
};

class RandomForestRegressor {
public:
    explicit RandomForestRegressor(RandomForestParams params = {}) : params_(params) {}
    void fit(const Matrix& features, const std::vector<double>& targets);
    double predict(const std::vector<double>& featureRow) const;
    std::vector<double> predictAll(const Matrix& features) const;
    std::vector<double> featureImportance() const;  // udział każdej cechy, suma = 1
    void printFeatureImportance(const std::vector<std::string>& featureNames) const;

private:
    RandomForestParams params_;
    std::vector<RegressionTree> trees_;
};

// ======================= XGBoost (gradient boosting) =======================
// Własna implementacja algorytmu XGBoost dla błędu kwadratowego (bez zewnętrznej biblioteki):
// start od średniej, każde kolejne płytkie drzewo uczy się reszt (y - aktualna predykcja),
// liście regularyzowane karą L2, krok uczenia = learningRate, losowanie wierszy i cech.
struct XGBoostParams {
    int roundCount = 300;
    double learningRate = 0.05;
    TreeParams treeParams{2, 5, 0, 1.0, 0.0};
    double rowSubsample = 0.8;
    double columnSubsample = 0.8;
    unsigned randomSeed = 42;
};

class XGBoostRegressor {
public:
    explicit XGBoostRegressor(XGBoostParams params = {}) : params_(params) {}
    void fit(const Matrix& features, const std::vector<double>& targets);
    double predict(const std::vector<double>& featureRow) const;
    std::vector<double> predictAll(const Matrix& features) const;
    std::vector<double> featureImportance() const;
    void printFeatureImportance(const std::vector<std::string>& featureNames) const;

private:
    XGBoostParams params_;
    double basePrediction_ = 0.0;
    std::vector<RegressionTree> trees_;
};
