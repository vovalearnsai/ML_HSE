import numpy as np
from collections import Counter

def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    sorted_indices = np.argsort(feature_vector)
    sorted_features = feature_vector[sorted_indices]
    sorted_target = target_vector[sorted_indices]
    unique_mask = sorted_features[:-1] != sorted_features[1:]

    if not np.any(unique_mask):
        return np.array([]), np.array([]), None, None

    thresholds = (sorted_features[:-1][unique_mask] + sorted_features[1:][unique_mask]) / 2.0

    n_samples = len(target_vector)
    n_left = np.arange(1, n_samples)[unique_mask]
    n_right = n_samples - n_left

    leaf_mask = (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)

    if not np.any(leaf_mask):
        return np.array([]), np.array([]), None, None

    thresholds = thresholds[leaf_mask]
    n_left = n_left[leaf_mask]
    n_right = n_right[leaf_mask]

    sum_1_all = np.cumsum(sorted_target)
    count_1_left = sum_1_all[:-1][unique_mask][leaf_mask]
    count_0_left = n_left - count_1_left

    total_1 = sum_1_all[-1]
    count_1_right = total_1 - count_1_left
    count_0_right = n_right - count_1_right

    p1_left = count_1_left / n_left
    p0_left = count_0_left / n_left
    p1_right = count_1_right / n_right
    p0_right = count_0_right / n_right

    # Расчет Джини: H(R) = 1 - p1^2 - p0^2
    h_left = 1 - p1_left**2 - p0_left**2
    h_right = 1 - p1_right**2 - p0_right**2

    # Q(R) = - (|Rl|/|R|) * H(Rl) - (|Rr|/|R|) * H(Rr)
    ginis = - (n_left / n_samples) * h_left - (n_right / n_samples) * h_right

    best_idx = np.argmax(ginis)
    threshold_best = thresholds[best_idx]
    gini_best = ginis[best_idx]

    return thresholds, ginis, threshold_best, gini_best


class DecisionTree:
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        # все объекты одного класса
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        min_split = self._min_samples_split if self._min_samples_split is not None else 2
        if len(sub_y) < min_split:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None

        min_leaf = self._min_samples_leaf if self._min_samples_leaf is not None else 1
        #от 0-го признака !
        for feature in range(sub_X.shape[1]):
            feature_type = self._feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature]
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks.get(key, 0)
                    ratio[key] = current_click / (current_count if current_count > 0 else 1)

                sorted_categories = list(map(lambda x: x[0], sorted(ratio.items(), key=lambda x: x[1])))
                categories_map = dict(zip(sorted_categories, range(len(sorted_categories))))
                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            if len(np.unique(feature_vector)) < 2:
                continue

            _, _, threshold, gini = find_best_split(feature_vector, sub_y, min_samples_leaf=min_leaf)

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

        node["left_child"], node["right_child"] = {}, {}

        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[np.logical_not(split)], sub_y[np.logical_not(split)], node["right_child"], depth + 1)  #y y забыли поставить logical not

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature_idx = node["feature_split"]
        feature_type = self._feature_types[feature_idx]
        val = x[feature_idx]

        go_left = False
        if feature_type == "real":
            if val < node["threshold"]:
                go_left = True
        elif feature_type == "categorical":
            if val in node["categories_split"]:
                go_left = True

        if go_left:
            return self._predict_node(x, node["left_child"])
        else:
            return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self._fit_node(X, y, self._tree)

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)

    def _get_max_depth_recursive(self, node):
        if node["type"] == "terminal":
            return 0
        left_depth = self._get_max_depth_recursive(node["left_child"])
        right_depth = self._get_max_depth_recursive(node["right_child"])
        return 1 + max(left_depth, right_depth)

    def get_depth(self):
        return self._get_max_depth_recursive(self._tree)
