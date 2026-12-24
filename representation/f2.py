#!/usr/bin/env python3

"""
Domain-agnostic FunSearch-based representation learner (F2 in the paper, Features FunSearch)

Resumable: pass resume_from=<checkpoint.json> to continue from the features of an earlier run.
num_iterations then counts the NEW iterations to run on top of the resumed features.
"""

import random
import json
import logging
import warnings
import datetime
from typing import Any, Optional

import numpy as np
import wandb

from domain import Domain
from feature_engine import Feature
from llm_generator import generate_features

logger = logging.getLogger(__name__)


class FunSearchLearner:
    def __init__(
        self,
        model: str,
        n_example_top_features: int,
        n_example_random_features: int,
        features_per_iteration: int,
        num_iterations: int = 10,
        feature_testset_size: int = 10000,
        n_estimators: int = 100,
        max_depth: int = 50,
        resume_from: Optional[str] = None,
    ):
        self._model = model
        self._n_examples_top_features = n_example_top_features
        self._n_examples_random_features = n_example_random_features
        self._features_per_iteration = features_per_iteration
        self._num_iterations = num_iterations
        self._feature_testset_size = feature_testset_size
        self._resume_from = resume_from

        self._trainer_kwargs = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
        )

    def _validate_features(
        self, feature_codes: list[str], domain: Domain, training_set: list[Any]
    ) -> list[Feature]:
        """Keep only the features that run on a sample of the training set and give finite values."""
        test_slice = training_set[: self._feature_testset_size]
        valid: list[Feature] = []
        for code in feature_codes:
            try:
                warnings.simplefilter('error')
                f = Feature(code, domain)
                for dp in test_slice:
                    assert np.isfinite(f.execute(domain.input_of(dp))).all(), \
                        "Feature produced non-finite values"
                valid.append(f)
            except Exception as e:
                logger.info(f"Skipping feature (execution failed): {e}\n{code}")
        return valid

    def learn_features(
        self,
        domain: Domain,
        training_set: list[Any],
        validation_set: list[Any],
    ) -> list[str]:
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        ckpt_name = f"funsearch_checkpoint_{ts}-{domain.domain_name()}.json"
        logger.info(f"Checkpoint file: {ckpt_name}")

        all_features: list[Feature] = []
        importances = []
        prev_valid_error: Optional[float] = None

        def _after_retrain_log_and_ckpt(valid_error: float):
            nonlocal prev_valid_error
            err_delta = (valid_error - prev_valid_error) if prev_valid_error is not None else 0.0
            wandb.log({"valid_error": valid_error, "error_delta": err_delta})
            logger.info(
                f"Error on validation set after retrain: {valid_error:.4f}"
                + (f" (delta {err_delta:+.4f})" if prev_valid_error is not None else "")
            )
            prev_valid_error = valid_error

            try:
                with open(ckpt_name, "w") as f:
                    json.dump({ "all_features": [f_.code for f_ in all_features] }, f)
            except Exception as e:
                logger.warning(f"Failed to write checkpoint {ckpt_name}: {e}")

        # 0) Resume: start from the features saved by an earlier run.
        # Use the SAME dataset, seed and val/eval ratios as that run, otherwise the
        # held-out subjects are no longer unseen by the search.
        if self._resume_from:
            with open(self._resume_from) as f:
                saved = json.load(f)
            saved_codes = saved["all_features"] if isinstance(saved, dict) else saved
            logger.info(f"Resuming from {self._resume_from}: {len(saved_codes)} saved features")
            all_features = self._validate_features(saved_codes, domain, training_set)
            n_dropped = len(saved_codes) - len(all_features)
            if n_dropped:
                logger.warning(f"{n_dropped} saved features failed validation and were dropped")
            if not all_features:
                raise ValueError(f"No usable features found in {self._resume_from}")
            _model, _, valid_e = domain.train_and_evaluate_simple_predictor(
                all_features,
                training_set,
                validation_set,
                self._trainer_kwargs,
            )
            importances = _model.feature_importances_.tolist()
            logger.info(f"Resumed with {len(all_features)} features")
            _after_retrain_log_and_ckpt(valid_e)

        for it in range(self._num_iterations):
            logger.info(f"Iteration {it+1}/{self._num_iterations}")
            logger.info("=" * 60)

            # 1) Propose features using LLM
            # 1a. Choose feature examples to show in the prompt.
            example_features_with_importances = []
            sorted_features = sorted(
                zip(all_features, importances),
                key=lambda fi: fi[1],
                reverse=True,
            )
            example_features_with_importances.extend(
                sorted_features[: self._n_examples_top_features]
            )
            example_features_with_importances.extend(
                random.sample(
                    sorted_features[self._n_examples_top_features :],
                    max(0, min(self._n_examples_random_features,
                               len(sorted_features) - self._n_examples_top_features))
                )
            )

            random.shuffle(example_features_with_importances)

            prompt = domain.format_funsearch_prompt(
                n_output_features=self._features_per_iteration,
                existing_features_with_importances=example_features_with_importances,
            )

            # 1b. Get LLM proposals.
            feature_codes: list[str] = generate_features(
                model=self._model,
                prompt=prompt,
            )

            # 2) Validate feature execution on a sample of positions
            new_features = self._validate_features(feature_codes, domain, training_set)

            if new_features:
                logger.info("New features:")
                for f in new_features:
                    logger.info(f" • {f.code}")
            else:
                logger.info("No working features generated this round.")

            # 3) Add all features to the model and retrain
            all_features.extend(new_features)
            if not all_features:
                # Nothing to train on yet (e.g. the LLM call failed in round 1): try again next round.
                logger.warning("No features yet, skipping retrain this round.")
                continue
            _model, _, valid_e = domain.train_and_evaluate_simple_predictor(
                all_features,
                training_set,
                validation_set,
                self._trainer_kwargs,
            )
            importances = _model.feature_importances_.tolist()
            _after_retrain_log_and_ckpt(valid_e)


        return [f.code for f in all_features]
