import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    order = np.argsort(feature_vector)
    x = np.asarray(feature_vector, dtype=float)[order]
    y = np.asarray(target_vector)[order]

    n = len(x)
    positions = np.arange(1, n)
    mask = (x[:-1] != x[1:]) & (positions >= min_samples_leaf) & (n - positions >= min_samples_leaf)
    positions = positions[mask]
    thresholds = (x[:-1][mask] + x[1:][mask]) / 2

    if len(thresholds) == 0:
        return thresholds, np.array([]), None, None

    count = np.cumsum(y == 1)
    p_left = count[positions - 1] / positions
    p_right = (count[-1] - count[positions - 1]) / (n - positions)

    h_left = 1 - p_left ** 2 - (1 - p_left) ** 2
    h_right = 1 - p_right ** 2 - (1 - p_right) ** 2
    ginis = -(positions * h_left + (n - positions) * h_right) / n

    best = np.where(np.isclose(ginis, ginis.max(), atol=1e-12, rtol=0))[0][0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        min_split = self._min_samples_split if self._min_samples_split is not None else 2
        min_leaf = self._min_samples_leaf if self._min_samples_leaf is not None else 1
        if (self._max_depth is not None and depth >= self._max_depth) or len(sub_y) < min_split or len(sub_y) < 2 * min_leaf:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if len(np.unique(feature_vector)) == 1:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_leaf)
            if gini is None:
                continue

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self._feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            left = float(x[feature]) < node["threshold"]
        else:
            left = x[feature] in node["categories_split"]

        if left:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self._tree = {}
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._feature_types = self.feature_types
        self._max_depth = self.max_depth
        self._min_samples_split = self.min_samples_split
        self._min_samples_leaf = self.min_samples_leaf
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
