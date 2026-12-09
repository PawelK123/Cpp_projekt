#include "TreeModels.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {

void validateTrainingData(const Matrix& features, const std::vector<double>& targets) {
    if (features.empty() || features.size() != targets.size()) {
        throw std::runtime_error("Liczba wierszy cech i celow musi byc rowna i > 0");
    }
}

// Ważność cechy = łączny zysk z podziałów po tej cesze, znormalizowany do sumy 1.
std::vector<double> computeFeatureImportance(const std::vector<RegressionTree>& trees) {
    std::vector<double> totalGain;
    for (const auto& tree : trees) {
        const auto& treeGain = tree.gainByFeature();
        totalGain.resize(treeGain.size(), 0.0);
        for (size_t feature = 0; feature < treeGain.size(); ++feature) totalGain[feature] += treeGain[feature];
    }
    const double gainSum = std::accumulate(totalGain.begin(), totalGain.end(), 0.0);
    if (gainSum > 0.0) {
        for (double& gain : totalGain) gain /= gainSum;
    }
    return totalGain;
}

void printImportance(const std::string& modelName, const std::vector<double>& importance,
                     const std::vector<std::string>& featureNames) {
    std::vector<size_t> order(importance.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return importance[a] > importance[b]; });
    std::cout << modelName << " - waznosc cech:\n";
    for (size_t feature : order) {
        const std::string name = feature < featureNames.size() ? featureNames[feature] : "x" + std::to_string(feature);
        std::cout << "  " << std::left << std::setw(30) << name << std::right << std::fixed << std::setprecision(1)
                  << std::setw(6) << 100.0 * importance[feature] << " %\n";
    }
}

}  // namespace

// ======================= Drzewo regresyjne =======================

double RegressionTree::scoreOf(double targetSum, size_t count) const {
    return targetSum * targetSum / (static_cast<double>(count) + params_.leafL2Penalty);
}

void RegressionTree::fit(const Matrix& features, const std::vector<double>& targets,
                         std::vector<int> rowIndices, std::mt19937& randomGenerator) {
    nodes_.clear();
    gainByFeature_.assign(features[0].size(), 0.0);
    buildNode(features, targets, rowIndices, 0, randomGenerator);
}

int RegressionTree::buildNode(const Matrix& features, const std::vector<double>& targets,
                              std::vector<int>& rowIndices, int depth, std::mt19937& randomGenerator) {
    const int nodeIndex = static_cast<int>(nodes_.size());
    nodes_.push_back(Node{});

    const size_t rowCount = rowIndices.size();
    double targetSum = 0.0;
    for (int row : rowIndices) targetSum += targets[row];
    nodes_[nodeIndex].value = targetSum / (static_cast<double>(rowCount) + params_.leafL2Penalty);

    const size_t minLeaf = static_cast<size_t>(std::max(1, params_.minSamplesLeaf));
    if (depth >= params_.maxDepth || rowCount < 2 * minLeaf) return nodeIndex;

    // Cechy do sprawdzenia: wszystkie albo losowy podzbiór.
    const int featureCount = static_cast<int>(features[0].size());
    std::vector<int> candidateFeatures(featureCount);
    std::iota(candidateFeatures.begin(), candidateFeatures.end(), 0);
    if (params_.featuresPerSplit > 0 && params_.featuresPerSplit < featureCount) {
        std::shuffle(candidateFeatures.begin(), candidateFeatures.end(), randomGenerator);
        candidateFeatures.resize(params_.featuresPerSplit);
    }

    // Szukamy najlepszego podziału: sortujemy wiersze po cesze i sprawdzamy każde miejsce cięcia.
    const double parentScore = scoreOf(targetSum, rowCount);
    double bestGain = params_.minSplitGain;
    int bestFeature = -1;
    double bestThreshold = 0.0;
    std::vector<int> sortedRows = rowIndices;
    for (int feature : candidateFeatures) {
        std::sort(sortedRows.begin(), sortedRows.end(),
                  [&](int a, int b) { return features[a][feature] < features[b][feature]; });
        double leftSum = 0.0;
        for (size_t splitPosition = 0; splitPosition + 1 < rowCount; ++splitPosition) {
            leftSum += targets[sortedRows[splitPosition]];
            const size_t leftCount = splitPosition + 1;
            const size_t rightCount = rowCount - leftCount;
            if (leftCount < minLeaf || rightCount < minLeaf) continue;
            const double leftValue = features[sortedRows[splitPosition]][feature];
            const double rightValue = features[sortedRows[splitPosition + 1]][feature];
            if (leftValue == rightValue) continue;
            const double gain = scoreOf(leftSum, leftCount) + scoreOf(targetSum - leftSum, rightCount) - parentScore;
            if (gain > bestGain) {
                bestGain = gain;
                bestFeature = feature;
                bestThreshold = 0.5 * (leftValue + rightValue);
            }
        }
    }
    if (bestFeature < 0) return nodeIndex;  // brak opłacalnego podziału - liść

    std::vector<int> leftRows, rightRows;
    for (int row : rowIndices) (features[row][bestFeature] <= bestThreshold ? leftRows : rightRows).push_back(row);
    gainByFeature_[bestFeature] += bestGain;

    // Indeksy, nie referencje: push_back w rekurencji może przenieść wektor nodes_.
    const int leftChild = buildNode(features, targets, leftRows, depth + 1, randomGenerator);
    const int rightChild = buildNode(features, targets, rightRows, depth + 1, randomGenerator);
    nodes_[nodeIndex].isLeaf = false;
    nodes_[nodeIndex].featureIndex = bestFeature;
    nodes_[nodeIndex].threshold = bestThreshold;
    nodes_[nodeIndex].leftChild = leftChild;
    nodes_[nodeIndex].rightChild = rightChild;
    return nodeIndex;
}

double RegressionTree::predict(const std::vector<double>& featureRow) const {
    int nodeIndex = 0;
    while (!nodes_[nodeIndex].isLeaf) {
        const Node& node = nodes_[nodeIndex];
        nodeIndex = featureRow[node.featureIndex] <= node.threshold ? node.leftChild : node.rightChild;
    }
    return nodes_[nodeIndex].value;
}

// ======================= Las losowy =======================

void RandomForestRegressor::fit(const Matrix& features, const std::vector<double>& targets) {
    validateTrainingData(features, targets);
    const int sampleCount = static_cast<int>(features.size());
    const int featureCount = static_cast<int>(features[0].size());

    TreeParams treeParams = params_.treeParams;
    if (treeParams.featuresPerSplit <= 0) treeParams.featuresPerSplit = std::max(1, featureCount / 3);

    std::mt19937 randomGenerator(params_.randomSeed);
    std::uniform_int_distribution<int> rowDistribution(0, sampleCount - 1);
    trees_.clear();
    trees_.reserve(params_.treeCount);
    for (int treeIndex = 0; treeIndex < params_.treeCount; ++treeIndex) {
        std::vector<int> bootstrapRows(sampleCount);
        for (int& row : bootstrapRows) row = rowDistribution(randomGenerator);
        RegressionTree tree(treeParams);
        tree.fit(features, targets, bootstrapRows, randomGenerator);
        trees_.push_back(std::move(tree));
    }
}

double RandomForestRegressor::predict(const std::vector<double>& featureRow) const {
    double predictionSum = 0.0;
    for (const auto& tree : trees_) predictionSum += tree.predict(featureRow);
    return predictionSum / static_cast<double>(trees_.size());
}

std::vector<double> RandomForestRegressor::predictAll(const Matrix& features) const {
    std::vector<double> predictions;
    for (const auto& row : features) predictions.push_back(predict(row));
    return predictions;
}

std::vector<double> RandomForestRegressor::featureImportance() const { return computeFeatureImportance(trees_); }

void RandomForestRegressor::printFeatureImportance(const std::vector<std::string>& featureNames) const {
    printImportance("Random Forest", featureImportance(), featureNames);
}

// ======================= XGBoost =======================

void XGBoostRegressor::fit(const Matrix& features, const std::vector<double>& targets) {
    validateTrainingData(features, targets);
    const int sampleCount = static_cast<int>(features.size());
    const int featureCount = static_cast<int>(features[0].size());

    TreeParams treeParams = params_.treeParams;
    treeParams.featuresPerSplit = std::max(1, static_cast<int>(std::round(params_.columnSubsample * featureCount)));
    const int rowsPerTree = std::max(1, static_cast<int>(std::round(params_.rowSubsample * sampleCount)));

    basePrediction_ = std::accumulate(targets.begin(), targets.end(), 0.0) / sampleCount;
    std::vector<double> currentPredictions(sampleCount, basePrediction_);
    std::vector<double> residuals(sampleCount);
    std::vector<int> allRows(sampleCount);
    std::iota(allRows.begin(), allRows.end(), 0);
    std::mt19937 randomGenerator(params_.randomSeed);

    trees_.clear();
    trees_.reserve(params_.roundCount);
    for (int round = 0; round < params_.roundCount; ++round) {
        // Reszty = ujemny gradient błędu kwadratowego.
        for (int row = 0; row < sampleCount; ++row) residuals[row] = targets[row] - currentPredictions[row];

        // Losowa podpróbka wierszy (bez zwracania).
        std::shuffle(allRows.begin(), allRows.end(), randomGenerator);
        std::vector<int> sampledRows(allRows.begin(), allRows.begin() + rowsPerTree);

        RegressionTree tree(treeParams);
        tree.fit(features, residuals, sampledRows, randomGenerator);
        for (int row = 0; row < sampleCount; ++row) {
            currentPredictions[row] += params_.learningRate * tree.predict(features[row]);
        }
        trees_.push_back(std::move(tree));
    }
}

double XGBoostRegressor::predict(const std::vector<double>& featureRow) const {
    double prediction = basePrediction_;
    for (const auto& tree : trees_) prediction += params_.learningRate * tree.predict(featureRow);
    return prediction;
}

std::vector<double> XGBoostRegressor::predictAll(const Matrix& features) const {
    std::vector<double> predictions;
    for (const auto& row : features) predictions.push_back(predict(row));
    return predictions;
}

std::vector<double> XGBoostRegressor::featureImportance() const { return computeFeatureImportance(trees_); }

void XGBoostRegressor::printFeatureImportance(const std::vector<std::string>& featureNames) const {
    printImportance("XGBoost", featureImportance(), featureNames);
}
