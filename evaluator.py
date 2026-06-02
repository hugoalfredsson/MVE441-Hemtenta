import os
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.base import clone
from sklearn.metrics import get_scorer


class Evaluator:

    def __init__(
        self,
        data,
        labels,
        grid,
        n_permutations,
        n_folds,
        mislabling_frac=0,
        sample_size=None,
        scoring=None,
        log_path="./outputs/logs",
        csv_path="./outputs/csv",
    ):
        """
        data             : Full dataset (DataFrame or array)
        labels           : Corresponding labels
        grid             : Configured GridSearchCV instance
        n_permutations   : Number of random shuffle permutations (outer loop)
        n_folds          : Number of folds per permutation (inner loop)
        mislabling_frac  : Fraction of training labels to randomly corrupt. Does not affect test data.
        sample_size      : If set, subsample training set to this size before tuning.
        scoring          : List of sklearn scorer name strings. Defaults to ["accuracy"].
        log_path         : Directory for .log output files
        csv_path         : Directory for .csv results output
        """

        self.grid = grid
        self.n_permutations = n_permutations
        self.n_folds = n_folds
        self.mislabling_frac = mislabling_frac
        self.sample_size = sample_size
        self.scoring = scoring if scoring is not None else ["accuracy"]
        self.log_path = log_path
        self.csv_path = csv_path

        # Convert to numpy once so all downstream code works on plain arrays
        self.data = np.array(data)
        self.labels = np.array(labels).ravel()

        # Derive one seed per permutation from p and k so runs are reproducible.
        # seed_i = p * k + i, giving a distinct and predictable seed for each permutation.
        self.seeds = [n_permutations * n_folds + i for i in range(n_permutations)]

        # Set up log file (one file per Evaluator instance, named by creation time)
        self.start_timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        os.makedirs(log_path, exist_ok=True)
        self.log_file = os.path.join(log_path, f"{self.start_timestamp}.log")
        self.output_logs = True

        self.results = None

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def evaluate(self, output_logs=True):
        self.output_logs = output_logs
        self.__log(self.__eval_start_message())

        records = []
        total_start = datetime.now()

        for perm_idx in range(self.n_permutations):
            records += self.__run_permutation(perm_idx)

        total_elapsed = (datetime.now() - total_start).total_seconds()

        # Collect results into a DataFrame and write CSV
        self.results = pd.DataFrame(records)
        os.makedirs(self.csv_path, exist_ok=True)
        csv_file = os.path.join(self.csv_path, f"{self.start_timestamp}.csv")
        self.results.to_csv(csv_file, index=False)
        self.__log(f"> Results saved to {csv_file}")
        self.__log(f"> Total runtime: {self.__format_elapsed(total_elapsed)}")

    # -------------------------------------------------------------------------
    # Evaluation loops
    # -------------------------------------------------------------------------

    def __run_permutation(self, perm_idx):
        """Run all k folds for one shuffle permutation. Returns a list of result records."""
        self.__log("=" * 60)
        self.__log(f"== Permutation {perm_idx+1}/{self.n_permutations}  (seed: {self.seeds[perm_idx]})")
        self.__log(f"== {datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}")
        self.__log(f"== Splitting data into {self.n_folds} folds")
        self.__log("=" * 60)
        self.__log("")

        perm_start = datetime.now()

        seed = self.seeds[perm_idx]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.data))
        folds = self.__split_k_folds(self.data[perm], self.labels[perm])

        records = []
        fold_best_params = []

        for fold_idx in range(self.n_folds):
            record, best_params = self.__run_fold(perm_idx, fold_idx, folds[fold_idx])
            records.append(record)
            fold_best_params.append(best_params)

        perm_elapsed = (datetime.now() - perm_start).total_seconds()
        self.__log_param_distribution(fold_best_params)
        self.__log(f"== Permutation {perm_idx+1} completed in {self.__format_elapsed(perm_elapsed)}")
        self.__log("")
        return records

    def __run_fold(self, perm_idx, fold_idx, fold):
        """Fit and evaluate one fold. Returns (result record dict, best_params dict)."""
        train_data, train_labels, test_data, test_labels = fold

        train_data_fit, train_labels_fit = self.__prepare_training_set(
            train_data, train_labels
        )

        # Log fold header
        self.__log("-" * 40)
        self.__log(f"  Fold {fold_idx+1}/{self.n_folds}")
        n_mislabeled = int(train_data_fit.shape[0] * self.mislabling_frac)
        self.__log(
            f"  Training set: {train_data.shape[0]} total, "
            f"{train_data_fit.shape[0]} used for tuning, "
            f"{n_mislabeled} mislabeled"
        )
        self.__log("  ...")

        # Clone so each fold gets a fresh estimator and doesn't overwrite self.grid state
        grid = clone(self.grid)

        # Fit
        start_time = datetime.now()
        grid.fit(train_data_fit, train_labels_fit)
        elapsed_seconds = (datetime.now() - start_time).total_seconds()

        self.__log(f"  CV tuning completed, took {self.__format_elapsed(elapsed_seconds)}")
        self.__log("  Best parameters found:")
        for param, value in grid.best_params_.items():
            self.__log(f"    {param}: {value}")
        self.__log(f"  Best CV score: {grid.best_score_:.4f}")
        self.__log("")

        # Score on test set
        test_scores = self.__score_test_set(grid.best_estimator_, test_data, test_labels)

        record = {
            "permutation": perm_idx + 1,
            "fold": fold_idx + 1,
            "mislabling_frac": self.mislabling_frac,
            "training_set_size": train_data_fit.shape[0],
            **test_scores,
        }
        return record, grid.best_params_

    # -------------------------------------------------------------------------
    # Training set preparation (sampling + mislabeling)
    # -------------------------------------------------------------------------

    def __prepare_training_set(self, train_data, train_labels):
        """Apply optional subsampling and label corruption to the training set."""
        if self.sample_size is not None:
            sample_idx = np.random.choice(train_data.shape[0], self.sample_size, replace=False)
            train_data = train_data[sample_idx]
            train_labels = train_labels[sample_idx]
        else:
            train_labels = train_labels.copy()

        if self.mislabling_frac > 0:
            train_labels = self.__apply_mislabeling(train_labels)

        return train_data, train_labels

    def __apply_mislabeling(self, labels):
        """Randomly replace a fraction of labels with a different class."""
        labels = labels.copy()
        classes = np.unique(labels)
        n_mislabeled = int(len(labels) * self.mislabling_frac)
        mislabel_idx = np.random.choice(len(labels), n_mislabeled, replace=False)

        # For each corrupted position, pick a random offset into the other classes
        # by shifting the true class index by a random non-zero amount (mod n_classes)
        n_classes = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        true_idx = np.array([class_to_idx[labels[i]] for i in mislabel_idx])
        shifts = np.random.randint(1, n_classes, size=n_mislabeled)
        labels[mislabel_idx] = classes[(true_idx + shifts) % n_classes]

        return labels

    # -------------------------------------------------------------------------
    # Scoring
    # -------------------------------------------------------------------------

    def __score_test_set(self, estimator, test_data, test_labels):
        """Evaluate estimator on the test fold using all configured scorers."""
        self.__log("  Test set scores:")
        scores = {}
        for scorer_name in self.scoring:
            score = get_scorer(scorer_name)(estimator, test_data, test_labels)
            scores[scorer_name] = score
            self.__log(f"    {scorer_name}: {score:.4f}")
        self.__log("")
        return scores

    # -------------------------------------------------------------------------
    # Logging helpers
    # -------------------------------------------------------------------------

    def __log(self, msg):
        if self.output_logs:
            print(msg)
        with open(self.log_file, "a") as f:
            f.write(msg + "\n")

    def __format_elapsed(self, total_seconds):
        h = int(total_seconds // 3600)
        m = int((total_seconds % 3600) // 60)
        s = int(total_seconds % 60)
        return f"{h:02}.{m:02}.{s:02}"

    def __log_param_distribution(self, fold_best_params):
        """Log how often each parameter value was selected across folds."""
        self.__log("-" * 40)
        self.__log(f"  Parameter distribution across {self.n_folds} folds:")
        for param in fold_best_params[0]:
            counts = {}
            for fold_params in fold_best_params:
                val = fold_params[param]
                counts[val] = counts.get(val, 0) + 1
            distribution = ", ".join(
                f"{val} ({count}x)"
                for val, count in sorted(counts.items(), key=lambda x: -x[1])
            )
            self.__log(f"    {param}: {distribution}")
        self.__log("")

    def __eval_start_message(self):
        return (
            "\n"
            ">\n"
            "> Starting evaluation...\n"
            f"> Start time: {datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}\n"
            f"> {self.n_permutations} permutations\n"
            f"> {self.n_folds} folds per permutation for performance evaluation\n"
            f"> A total of {self.n_permutations * self.n_folds} CV loops will be preformed\n"
            ">\n"
            f"> Mislabling fraction: {self.mislabling_frac}\n"
            f"> Tuning sample size: {self.sample_size if self.sample_size is not None else 'full training set'}\n"
            f"> Scoring metrics: {', '.join(self.scoring)}\n"
            f"> Permutation seeds: {self.seeds}\n"
            ">\n"
            "\n"
        )

    # -------------------------------------------------------------------------
    # Data splitting
    # -------------------------------------------------------------------------

    def __split_k_folds(self, data, labels):
        """Returns list of k (train_data, train_labels, test_data, test_labels) tuples."""
        fold_size = len(data) // self.n_folds
        folds = []

        for fold_idx in range(self.n_folds):
            test_start = fold_idx * fold_size
            test_end = test_start + fold_size if fold_idx < self.n_folds - 1 else len(data)
            train_idx = np.r_[0:test_start, test_end:len(data)]

            folds.append((
                data[train_idx], labels[train_idx],
                data[test_start:test_end], labels[test_start:test_end],
            ))

        return folds
