function evaluationChart(points, xKey, yKey, color, label, reference = "diagonal") {
    const coordinates = points.map(point => {
        const x = 35 + Number(point[xKey]) * 250;
        const y = 185 - Number(point[yKey]) * 150;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    const referenceLine = reference === "diagonal"
        ? '<path d="M35 185L285 35" fill="none" stroke="#718096" stroke-dasharray="4 4"/>'
        : `<path d="M35 ${185 - Number(reference) * 150}H285" fill="none" stroke="#718096" stroke-dasharray="4 4"/>`;
    return `<svg viewBox="0 0 300 220" role="img" aria-label="${label}">
        <path d="M35 35V185H285" fill="none" stroke="#718096"/>
        ${referenceLine}
        <polyline points="${coordinates}" fill="none" stroke="${color}" stroke-width="3"/>
        <text x="35" y="210" fill="#8fa5bd" font-size="10">0</text>
        <text x="275" y="210" fill="#8fa5bd" font-size="10">1</text>
        <text x="5" y="40" fill="#8fa5bd" font-size="10">1</text>
        <text x="5" y="187" fill="#8fa5bd" font-size="10">0</text>
    </svg>`;
}

function policyTable(benchmark) {
    const names = ["no_action", "always_retry", "fixed_rule", "recoverai_policy"];
    return `<div class="tablewrap"><table class="table"><thead><tr>
        <th>Strategy</th>        <th>Actions</th><th>All outcomes</th><th>Action successes</th><th>Retries failed</th>
        <th>Escalations</th><th>Gross simulated</th><th>Cost</th><th>Net simulated</th><th>Net Δ vs none</th>
        </tr></thead><tbody>${names.map(name => {
        const item = benchmark[name];
        return `<tr><td>${esc(name)}</td><td>${item.actions_performed}</td>
            <td>${item.simulated_successful_recoveries}</td><td>${item.simulated_action_successes}</td>
            <td>${item.failed_retry_attempts}</td>
            <td>${item.escalations_requested}</td><td>${money(item.simulated_recovered_amount)}</td>
            <td>${money(item.estimated_operational_cost)}</td><td>${money(item.net_simulated_value)}</td>
            <td>${money(item.incremental_simulated_value_vs_no_action)}</td></tr>`;
    }).join("")}</tbody></table></div>`;
}

function subgroupTable(subgroups) {
    const rows = [];
    for (const [dimension, groups] of Object.entries(subgroups)) {
        for (const [name, metrics] of Object.entries(groups)) {
            rows.push(`<tr><td>${esc(dimension)}</td><td>${esc(name)}</td><td>${metrics.rows}</td>
                <td>${metrics.positive_rate}</td><td>${metrics.roc_auc ?? "n/a"}</td>
                <td>${metrics.precision}</td><td>${metrics.recall}</td><td>${metrics.brier_score}</td></tr>`);
        }
    }
    return rows.join("");
}

window.runEval = async function () {
    const panel = document.getElementById("ev");
    const rowCount = Number(document.getElementById("evaluationRows").value);
    panel.innerHTML = `Running ${rowCount.toLocaleString()}-row model, calibration, and policy experiments…`;
    try {
        const metrics = await get(`/api/evaluate?rows=${rowCount}`, {method: "POST"});
        const modelNames = ["logistic_regression", "decision_tree", "random_forest",
            "gradient_boosting", "xgboost", "dummy"];
        const modelRows = modelNames.map(name => {
            const model = metrics.model_benchmark[name];
            return `<tr><td>${esc(name)}</td><td>${model.roc_auc}</td><td>${model.pr_auc}</td>
                <td>${model.f1}</td><td>${model.brier_score}</td>
                <td>${model.cv.roc_auc.mean} ± ${model.cv.roc_auc.std}</td>
                <td>${model.cv.f1.mean} ± ${model.cv.f1.std}</td>
                <td>${model.training_time_seconds}</td><td>${model.inference_time_ms_per_row}</td></tr>`;
        }).join("");
        const thresholds = metrics.calibration.threshold_metrics;
        const selected = metrics.validation_threshold_selection;
        const interval = metrics.test_bootstrap_95_percent_intervals;
        const featureRows = metrics.permutation_feature_importance.slice(0, 8)
            .map(item => `<tr><td>${esc(item.feature)}</td><td>${item.mean}</td><td>${item.std}</td></tr>`)
            .join("");
        const coefficientRows = metrics.logistic_coefficient_summary
            .map(item => `<tr><td>${esc(item.feature)}</td><td>${item.coefficient}</td></tr>`)
            .join("");
        const scenarioRows = Object.entries(metrics.sensitivity_analysis).map(([name, item]) =>
            `<tr><td>${esc(name)}</td><td>${item.roc_auc}</td><td>${item.pr_auc}</td><td>${item.f1}</td><td>${item.brier_score}</td></tr>`
        ).join("");
        panel.innerHTML = `
            <div class="label">Seed 101 · ${metrics.evaluation_rows.toLocaleString()} generated rows ·
                train ${metrics.train_rows.toLocaleString()} / validation ${metrics.validation_rows.toLocaleString()} /
                final test ${metrics.test_rows.toLocaleString()} · classification threshold 0.50</div>
            <div class="kv">
                <div><div class="k">ROC-AUC / PR-AUC</div><div class="v">${metrics.roc_auc} / ${metrics.pr_auc}</div></div>
                <div><div class="k">Precision / recall / F1</div><div class="v">${metrics.precision} / ${metrics.recall} / ${metrics.f1}</div></div>
                <div><div class="k">Brier score</div><div class="v">${metrics.brier_score}</div></div>
                <div><div class="k">Confusion (TN, FP, FN, TP)</div><div class="v">${metrics.confusion_matrix.tn}, ${metrics.confusion_matrix.fp}, ${metrics.confusion_matrix.fn}, ${metrics.confusion_matrix.tp}</div></div>
            </div>
            <div class="label" style="margin-top:12px">Validation cost rule: FP = ${selected.false_positive_cost_units},
                FN = ${selected.false_negative_cost_units} abstract cost units. Selected threshold ${selected.selected_threshold}
                on validation only; final-test cost ${metrics.cost_sensitive_test_metrics.mean_cost_units} abstract units.
                Operational policy confidence remains ${metrics.policy_confidence_threshold}, a separate control.</div>
            <div class="v">Selected-threshold test precision / recall / F1:
                ${metrics.cost_sensitive_test_metrics.precision} / ${metrics.cost_sensitive_test_metrics.recall} /
                ${metrics.cost_sensitive_test_metrics.f1}</div>
            <div class="label" style="margin-top:12px">Primary test bootstrap 95% intervals (stratified resampling; descriptive, not population guarantees)</div>
            <div class="v">ROC-AUC ${interval.roc_auc.lower_95}–${interval.roc_auc.upper_95} ·
                F1 ${interval.f1.lower_95}–${interval.f1.upper_95} ·
                Brier ${interval.brier_score.lower_95}–${interval.brier_score.upper_95}</div>
            <div class="label" style="margin-top:12px">Six-model benchmark · test metrics and five-fold training CV (mean ± SD)</div>
            <div class="tablewrap"><table class="table"><thead><tr><th>Model</th><th>Test AUC</th><th>PR-AUC</th><th>F1</th><th>Brier</th><th>CV AUC</th><th>CV F1</th><th>Fit seconds</th><th>Inference ms/row</th></tr></thead>
                <tbody>${modelRows}</tbody></table></div>
            <div class="label" style="margin-top:12px">Calibration and precision-recall curves · final test only · ECE ${metrics.calibration.expected_calibration_error}</div>
            <div class="kv"><div><div class="k">Reliability curve · diagonal is perfect calibration</div>
                ${evaluationChart(metrics.calibration.bins, "mean_probability", "observed_rate", "#65e6c0", "Reliability curve")}</div>
                <div><div class="k">Precision-recall curve · AP ${metrics.precision_recall_curve.average_precision}</div>
                ${evaluationChart(metrics.precision_recall_curve.points, "recall", "precision", "#8cc8ff", "Precision recall curve", metrics.test_positive_rate)}</div></div>
            <div class="label" style="margin-top:12px">Threshold comparison on final test · this is diagnostic, selection used validation only</div>
            <div class="tablewrap"><table class="table"><thead><tr><th>Threshold</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
                <tbody>${thresholds.map(item => `<tr><td>${item.threshold}</td><td>${item.precision}</td><td>${item.recall}</td><td>${item.f1}</td></tr>`).join("")}</tbody></table></div>
            <div class="label" style="margin-top:12px">Action-specific policy simulation · seeded synthetic potential outcomes and assumed costs</div>
            ${policyTable(metrics.policy_benchmark)}
            <p class="muted">${esc(metrics.policy_benchmark.assumptions.interpretation)}
                The all-outcomes column includes natural synthetic outcomes for rows with no intervention; action successes count only the chosen retry/link.
                Retry cost ${money(metrics.policy_benchmark.assumptions.retry_operational_cost)} and payment-link
                cost ${money(metrics.policy_benchmark.assumptions.payment_link_operational_cost)} are illustrative assumptions,
                not measured merchant expenses.</p>
            <details><summary>Subgroup diagnostics (synthetic payment/gateway/category groups; not protected-group fairness evidence)</summary>
                <div class="tablewrap"><table class="table"><thead><tr><th>Dimension</th><th>Group</th><th>n</th><th>Positive rate</th><th>AUC</th><th>Precision</th><th>Recall</th><th>Brier</th></tr></thead>
                <tbody>${subgroupTable(metrics.test_subgroup_performance)}</tbody></table></div></details>
            <details><summary>Coefficients, permutation importance and generator sensitivity</summary>
                <div class="label">Largest absolute logistic coefficients (standardized numeric / one-hot input scale)</div>
                <table class="table"><thead><tr><th>Transformed feature</th><th>Coefficient</th></tr></thead><tbody>${coefficientRows}</tbody></table>
                <div class="label">Permutation importance by test ROC-AUC decrease</div>
                <table class="table"><thead><tr><th>Feature</th><th>Mean</th><th>SD</th></tr></thead><tbody>${featureRows}</tbody></table>
                <div class="label">Scenario-shift results (trained on default synthetic data)</div>
                <table class="table"><thead><tr><th>Scenario</th><th>AUC</th><th>PR-AUC</th><th>F1</th><th>Brier</th></tr></thead><tbody>${scenarioRows}</tbody></table>
            </details>
            <div class="label" style="margin-top:12px">Temporal seed 106: train ${metrics.temporal_train_rows.toLocaleString()},
                test ${metrics.temporal_test_rows.toLocaleString()}, ROC-AUC ${metrics.temporal_split.roc_auc},
                F1 ${metrics.temporal_split.f1}. Five-seed logistic F1:
                ${metrics.repeated_run_summary.logistic_regression.f1.mean} ± ${metrics.repeated_run_summary.logistic_regression.f1.std}.</div>
            <p class="muted">Synthetic-data findings only. The policy simulator is not connected to payment services; simulated recovered amounts
                and net values are not real revenue, observed costs, causal uplift, or production performance.</p>`;
    } catch (error) {
        panel.innerHTML = `<div class="decision block">${esc(error.message)}</div>`;
    }
};
