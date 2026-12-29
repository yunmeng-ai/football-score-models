from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataSources:
    fifa_schedule_url: str = "https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026/match-schedule"
    fifa_ranking_url: str = "https://inside.fifa.com/fifa-world-ranking/men"
    statsbomb_competitions_url: str = (
        "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"
    )

    def download_text(self, url: str, timeout_seconds: int = 30) -> str:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "wc90/0.1 data collection"},
        )
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            payload = response.read()
            charset = response.headers.get_content_charset()
            if charset is not None:
                try:
                    return payload.decode(charset)
                except LookupError:
                    pass
            return payload.decode("utf-8")

    def cache_url(self, url: str, target: str | Path) -> Path:
        target_path = Path(target)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(self.download_text(url), encoding="utf-8")
        return target_path

    def load_statsbomb_competitions(self) -> list[dict[str, object]]:
        return json.loads(self.download_text(self.statsbomb_competitions_url))
