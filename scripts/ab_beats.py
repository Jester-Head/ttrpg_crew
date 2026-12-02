"""Fixed-scenario harness for comparing local models and engine settings."""

from __future__ import annotations

import os
import random

os.environ["TTRPG_DEBUG"] = "1"

from dotenv import load_dotenv


def build_scenario(companion_name: str) -> list[str]:
    return [
        "",
        "I take the vial and ask what the Conclave will want in return.",
        f"I ask {companion_name} whether the canals are safe to move through tonight.",
        "I refuse, hand the vial back, and turn to leave.",
    ]


def main() -> None:
    load_dotenv()
    random.seed(0)

    from ttrpg_crew.main import _build_flow

    flow = _build_flow()
    print(
        f"\n[ab] model={getattr(flow.llm, 'model', '?')}  tier={flow.tier}  "
        f"direct_companions={flow.use_direct_companions}\n"
    )

    companion_name = next(
        (c.name for c in flow.game_state.characters.values()), "my companion"
    )
    scenario = build_scenario(companion_name)

    for i, player_input in enumerate(scenario):
        header = "OPENING" if (i == 0 and not player_input) else f"INPUT: {player_input}"
        print("\n" + "=" * 72)
        print(f"BEAT {i + 1}  {header}")
        print("=" * 72)
        beat = flow.kickoff(player_input=player_input)
        print("\n--- beat text ---")
        print(str(beat).strip())


if __name__ == "__main__":
    main()
