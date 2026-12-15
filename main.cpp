#include "LinearRegression.h"
#include "RidgeRegression.h"
#include "TreeModels.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

struct Dataset {
    Matrix x;
    std::vector<double> y;
    std::vector<std::string> names;
};

Dataset loadCSV(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Nie mozna otworzyc: " + path);
    Dataset data;
    std::string line, cell;
    std::getline(file, line); // Season,Squad,GF,GA,Pts,Possesion,xG
    while (std::getline(file, line)) {
        if (line.empty() || line == "\r") continue;
        std::stringstream row(line);
        std::vector<std::string> fields;
        while (std::getline(row, cell, ',')) fields.push_back(cell);
        if (fields.size() != 7) throw std::runtime_error("Niepoprawny wiersz CSV: " + line);
        data.names.push_back(fields[0] + " " + fields[1]);
        data.x.push_back({std::stod(fields[2]), std::stod(fields[3]),
                          std::stod(fields[5]), std::stod(fields[6])});
        data.y.push_back(std::stod(fields[4]));
    }
    if (data.x.empty()) throw std::runtime_error("Pusty zbior: " + path);
    return data;
}

void evaluate(const std::string& name, const Dataset& test,
              const std::vector<double>& predictions) {
    double mae = 0, mse = 0;
    for (size_t i = 0; i < test.y.size(); ++i) {
        double error = predictions[i] - test.y[i];
        mae += std::abs(error);
        mse += error * error;
    }
    std::cout << std::fixed << std::setprecision(3) << std::left
              << std::setw(22) << name << std::right
              << std::setw(12) << mae / test.y.size()
              << std::setw(12) << std::sqrt(mse / test.y.size()) << '\n';
}

int main() {
    try {
        const auto train = loadCSV("dane/wynik/train_dataset.csv");
        const auto test = loadCSV("dane/wynik/tabela_polaczona_2026-27.csv");
        std::cout << "Trening: " << train.y.size() << ", test: " << test.y.size() << '\n';

        LinearRegression linear;
        linear.fit(train.x, train.y);
        const double lambda = RidgeRegression::chooseBestLambda(train.x, train.y,
            {0.01, 0.1, 1.0, 10.0, 100.0});
        RidgeRegression ridge(lambda);
        ridge.fit(train.x, train.y);
        RandomForestRegressor forest;
        forest.fit(train.x, train.y);
        XGBoostRegressor boost;
        boost.fit(train.x, train.y);

        const auto p1 = linear.predictAll(test.x);
        const auto p2 = ridge.predictAll(test.x);
        const auto p3 = forest.predictAll(test.x);
        const auto p4 = boost.predictAll(test.x);

        std::cout << "\n" << std::left << std::setw(22) << "Model" << std::right
                  << std::setw(12) << "MAE" << std::setw(12) << "RMSE" << '\n';
        evaluate("Linear Regression", test, p1);
        evaluate("Ridge Regression", test, p2);
        evaluate("Random Forest", test, p3);
        evaluate("XGBoost", test, p4);

        // Osobna tabela dla kazdego modelu, od najwyzszej prognozy punktow.
        const auto printRanking = [&](const std::string& model,
                                      const std::vector<double>& points) {
            std::vector<size_t> order(points.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (points[a] != points[b]) return points[a] > points[b];
                return test.names[a] < test.names[b];
            });

            std::cout << "\n=== " << model << " - tabela 2026/27 ===\n";
            std::cout << std::left << std::setw(9) << "Miejsce"
                      << std::setw(35) << "Sezon / druzyna" << std::right
                      << std::setw(15) << "Pkt prognoza"
                      << std::setw(15) << "Pkt w CSV" << '\n';
            std::cout << std::string(74, '-') << '\n';
            for (size_t j = 0; j < order.size(); ++j) {
                const size_t i = order[j];
                std::cout << std::fixed << std::setprecision(2) << std::left
                          << std::setw(9) << j + 1
                          << std::setw(35) << test.names[i] << std::right
                          << std::setw(15) << points[i]
                          << std::setw(15) << test.y[i] << '\n';
            }
        };
        printRanking("Linear Regression", p1);
        printRanking("Ridge Regression", p2);
        printRanking("Random Forest", p3);
        printRanking("XGBoost", p4);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Blad: " << e.what() << '\n';
        return 1;
    }
}
