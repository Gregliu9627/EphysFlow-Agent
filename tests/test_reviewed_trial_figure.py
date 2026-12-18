"""Repeated stimuli with only one observable animal in the second condition."""
import pandas as pd

from playbooks.repeated_stim_adaptation import _save_adaptation_figure


def test_available_animals_and_no_singleton_sem(tmp_path):
    trials = pd.DataFrame({
        "group": ["PRE"] * 4 + ["AFT"] * 2, "inference_unit_id": list("112211"),
        "analysis_label": ["trial_01", "trial_02"] * 3, "delta_rate_hz": [1., 2., 3., 4., 5., 6.],
    })

    class InspectFigure:
        output_dir = tmp_path

        def save_figure(self, name, fig, **kwargs):
            import matplotlib.pyplot as plt

            ax = fig.axes[0]
            assert ax.get_legend_handles_labels()[1] == ["PRE (n=2)", "AFT (n=1)"]
            assert len(ax.collections) == 1
            assert "complete pairs only" in fig.texts[0].get_text()
            plt.close(fig)
            return []

    _save_adaptation_figure(InspectFigure(), trials, "stim")
