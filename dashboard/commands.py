"""Header shortcuts and validated workspace navigation for running4ever."""

from pathlib import Path

import pandas as pd
import streamlit as st

_FRONTEND = Path(__file__).with_name("frontend")
_commands = st.components.v2.component(
    "running4ever.commands",
    css=(_FRONTEND / "commands.css").read_text(encoding="utf-8"),
    js=(_FRONTEND / "commands.js").read_text(encoding="utf-8"),
)


def _choices(
    trials: pd.DataFrame, trial: pd.Series | None
) -> tuple[list[dict], dict[str, tuple[object, str]]]:
    """Only send display strings to the browser. Keep the original IDs here."""
    options, targets = [], {}
    if trials.empty:
        return options, targets
    speed = trial.get("speed") if trial is not None else None
    selected = trial.get("trial") if trial is not None else None
    index = trials[["participant", "trial", "speed"]]
    for runner, rows in index.groupby("participant", sort=False):
        label = str(runner)
        if label.isdecimal():
            label = label.zfill(3)
        # Prefer the same trial, then the same speed, then an available trial.
        choice = rows.iloc[0].trial
        for row in rows.itertuples(index=False):
            if row.trial == selected or (row.speed == speed and choice != selected):
                choice = row.trial
            key = f"trial/{row.trial}"
            targets[key] = (runner, str(row.trial))
            options.append(
                {
                    "key": key,
                    "kind": "trial",
                    "title": str(row.trial),
                    "detail": f"{row.speed:g} m/s" if pd.notna(row.speed) else "",
                    "current": row.trial == selected,
                }
            )
        key = f"participant/{runner}"
        targets[key] = (runner, str(choice))
        options.append(
            {
                "key": key,
                "kind": "participant",
                "title": f"Runner {label}",
                "detail": str(choice),
                "current": choice == selected,
            }
        )
    return options, targets


def command_bar(
    pages: dict[str, str], trials: pd.DataFrame, trial: pd.Series | None, dark: bool
) -> None:
    """Apply commands before Streamlit rebuilds the keyed workspace controls."""
    options, targets = _choices(trials, trial)

    def apply_command() -> None:
        state = st.session_state
        key = state["r4_commands"].command
        if not isinstance(key, str):
            return
        if key in pages:
            state.navigation = key
        elif key in targets:
            state.participant, state.trial = targets[key]
        elif key == "theme":
            state.dark = not dark
            st.query_params["theme"] = "dark" if state.dark else "light"

    _commands(
        key="r4_commands",
        data={
            "pages": list(pages),
            "page": st.session_state.get("navigation"),
            "options": options,
            "dark": dark,
        },
        height=34,
        on_command_change=apply_command,
    )
