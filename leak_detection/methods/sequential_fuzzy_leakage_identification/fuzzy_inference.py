"""Fuzzy rule base and multiscale pressure features for SFLI."""

import numpy as np
import pandas as pd


class LeakageFIS:
    def __init__(self, thr_diff1_rate, thr_diff4_rate, thr_diff7_rate):
        self.th_diff1_rate = thr_diff1_rate
        self.th_diff4_rate = thr_diff4_rate
        self.th_diff7_rate = thr_diff7_rate
        # 置信度映射
        self.CONFIDENCE_MAP = {'Low': 0.5, 'High': 0.8}

        # 格式: ((diff1, diff4, diff7), (state, confidence))
        self.RULES = [
            # === Leak (渐进泄漏) ===
            (('PD', 'PD', 'PD'), ('Leak', 'High')),
            (('PD', 'PD', 'ND'), ('Leak', 'High')),
            (('PD', 'PD', 'Z'), ('Leak', 'High')),
            (('PD', 'ND', 'PD'), ('Leak', 'High')),
            (('PD', 'Z', 'PD'), ('Leak', 'High')),
            (('Z', 'PD', 'PD'), ('Leak', 'High')),
            # 低置信度
            (('Z', 'Z', 'PD'), ('Leak', 'Low')),
            (('Z', 'PD', 'Z'), ('Leak', 'Low')),
            (('PD', 'Z', 'Z'), ('Leak', 'Low')),
            (('PD', 'Z', 'ND'), ('Leak', 'Low')),
            (('PD', 'ND', 'Z'), ('Leak', 'Low')),
            (('PD', 'ND', 'ND'), ('Leak', 'Low')),
            (('Z', 'ND', 'PD'), ('Leak', 'Low')),
            (('Z', 'PD', 'ND'), ('Leak', 'Low')),

            # === End (泄漏结束) ===
            # 高置信度
            (('ND', 'ND', 'PD'), ('End', 'High')),
            (('ND', 'ND', 'Z'), ('End', 'High')),
            (('ND', 'ND', 'ND'), ('End', 'High')),
            (('ND', 'PD', 'ND'), ('End', 'High')),
            (('ND', 'Z', 'ND'), ('End', 'High')),
            # 低置信度
            (('ND', 'PD', 'PD'), ('End', 'Low')),
            (('ND', 'PD', 'Z'), ('End', 'Low')),
            (('ND', 'Z', 'Z'), ('End', 'Low')),
            (('ND', 'Z', 'PD'), ('End', 'Low')),

            # === Noise (噪音) ===
            # 高置信度
            (('Z', 'Z', 'Z'), ('Noise', 'High')),
            # 低置信度
            (('Z', 'Z', 'ND'), ('Noise', 'Low')),
            (('Z', 'ND', 'Z'), ('Noise', 'Low')),
            (('Z', 'ND', 'ND'), ('Noise', 'Low')),
        ]
        self.rule_columns = [f"rule_{i + 1:02d}" for i in range(len(self.RULES))]

    def trapezoid(self, x, a, b, c, d):
        """梯形隶属函数"""
        return max(min((x - a) / (b - a), 1, (d - x) / (d - c)), 0) if b != a and d != c else 0

    def triangle(self, x, a, b, c):
        """三角隶属函数"""
        return max(min((x - a) / (b - a), (c - x) / (c - b)), 0) if b != a and c != b else 0

    def update_params(self, origin):
        self.TH_DIFF1 = self.th_diff1_rate * (origin + 0.1)
        self.TH_DIFF4 = self.th_diff4_rate * (origin + 0.1)
        self.TH_DIFF7 = self.th_diff7_rate * (origin + 0.1)

    def fuzzify_diff1(self, x):
        return {
            'ND': self.trapezoid(x, -1e6, -self.TH_DIFF1 * 2, -self.TH_DIFF1 * 1.5, -self.TH_DIFF1 * 0.5),
            'Z': self.triangle(x, -self.TH_DIFF1, 0, self.TH_DIFF1),
            'PD': self.trapezoid(x, self.TH_DIFF1 * 0.5, self.TH_DIFF1 * 1.5, self.TH_DIFF1 * 2, 1e6),
        }

    def fuzzify_diff4(self, x):
        return {
            'ND': self.trapezoid(x, -1e6, -self.TH_DIFF4 * 2, -self.TH_DIFF4, 0),
            'Z': self.triangle(x, -self.TH_DIFF4, 0, self.TH_DIFF4),
            'PD': self.trapezoid(x, 0, self.TH_DIFF4, self.TH_DIFF4 * 2, 1e6),
        }

    def fuzzify_diff7(self, x):
        return {
            'ND': self.trapezoid(x, -1e6, -self.TH_DIFF7 * 2, -self.TH_DIFF7, 0),
            'Z': self.triangle(x, -self.TH_DIFF7, 0, self.TH_DIFF7),
            'PD': self.trapezoid(x, 0, self.TH_DIFF7, self.TH_DIFF7 * 2, 1e6),
        }

    def _evaluate_point_details(self, origin, diff1_val, diff4_val, diff7_val):
        self.update_params(origin)
        mu_diff1 = self.fuzzify_diff1(diff1_val)
        mu_diff4 = self.fuzzify_diff4(diff4_val)
        mu_diff7 = self.fuzzify_diff7(diff7_val)
        output_strength = {'Leak': 0, 'End': 0, 'Noise': 0}
        rule_scores = []
        for conds, (state, conf_label) in self.RULES:
            d1, d4, d7 = conds
            strength = min(mu_diff1[d1], mu_diff4[d4], mu_diff7[d7]) * self.CONFIDENCE_MAP[conf_label]
            rule_scores.append(strength)
            output_strength[state] = max(output_strength[state], strength)
        final_state = max(output_strength, key=lambda k: output_strength[k])
        inference_record = {
            "TH_DIFF1": self.TH_DIFF1,
            "TH_DIFF4": self.TH_DIFF4,
            "TH_DIFF7": self.TH_DIFF7,
            "mu_diff1_ND": mu_diff1['ND'], "mu_diff1_Z": mu_diff1['Z'], "mu_diff1_PD": mu_diff1['PD'],
            "mu_diff4_ND": mu_diff4['ND'], "mu_diff4_Z": mu_diff4['Z'], "mu_diff4_PD": mu_diff4['PD'],
            "mu_diff7_ND": mu_diff7['ND'], "mu_diff7_Z": mu_diff7['Z'], "mu_diff7_PD": mu_diff7['PD'],
            "fuzzy_state": final_state,
        }
        return final_state, output_strength, inference_record, rule_scores

    def evaluate_point(self, origin, diff1_val, diff4_val, diff7_val):
        state, scores, _, _ = self._evaluate_point_details(origin, diff1_val, diff4_val, diff7_val)
        return state, scores

    def evaluate_series(self, origin, df, *, collect_details=False):
        results = []
        inference_rows = []
        rule_rows = []
        for _, row in df.iterrows():
            state, conf, record, scores = self._evaluate_point_details(
                origin, row['diff_1d'], row['diff_4d'], row['diff_7d']
            )
            results.append([origin, state, conf['Leak'], conf['End'], conf['Noise']])
            if collect_details:
                inference_rows.append({
                    "reference_pressure_diff": origin,
                    "diff_1d": row["diff_1d"],
                    "diff_4d": row["diff_4d"],
                    "diff_7d": row["diff_7d"],
                    **record,
                })
                rule_rows.append(scores)
        df_res = df.copy()
        df_res[['reference_pressure_diff', 'state', 'leak_score', 'end_score', 'noise_score']] = results
        if not collect_details:
            return df_res
        inference_df = pd.DataFrame(inference_rows, index=df.index)
        rule_df = pd.DataFrame(rule_rows, index=df.index, columns=self.rule_columns)
        return df_res, inference_df, rule_df


def compute_multiscale_features(y: pd.Series):
    """基于时间差分的多尺度特征提取。"""
    df = pd.DataFrame({'reference_pressure_diff': y})
    df['diff_1d'] = df['reference_pressure_diff'].diff(1).fillna(df['reference_pressure_diff'])
    df['diff_4d'] = df['reference_pressure_diff'].diff(4).fillna(df['reference_pressure_diff'])
    df['diff_7d'] = df['reference_pressure_diff'].diff(7).fillna(df['reference_pressure_diff'])
    return df
