"""One-shot: perceive all voice notes + images, caching to media_cache/.

  python preprocess_media.py          # process anything not yet cached
  python preprocess_media.py --force  # recompute everything (re-pays)
  python preprocess_media.py --dry    # report cached vs to-process, no network

Idempotent: already-cached media is skipped. Logs newly-processed vs cached and
prints estimated spend at the end.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router import perception  # noqa: E402
from notif_router.cost import print_spend_summary  # noqa: E402
from notif_router.data import DataStore  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("preprocess")


def _process(kind, items, cache_path_fn, perceive_fn, get_path, force, dry):
    new = cached = failed = 0
    for media_id in items:
        cache_path = cache_path_fn(media_id)
        if cache_path.exists() and not force:
            cached += 1
            log.info("%s %s: cached", kind, media_id)
            continue
        if dry:
            new += 1
            log.info("%s %s: WOULD process", kind, media_id)
            continue
        try:
            perceive_fn(media_id, get_path(media_id), force=force)
            new += 1
            log.info("%s %s: processed", kind, media_id)
        except Exception as exc:  # noqa: BLE001 — one bad item must not abort the batch
            failed += 1
            log.error("%s %s: FAILED %s: %s", kind, media_id, type(exc).__name__, exc)
    return new, cached, failed


def main(force: bool, dry: bool) -> int:
    store = DataStore.load()

    a_new, a_cached, a_failed = _process(
        "audio", store.voice_notes, perception.audio_cache_path,
        perception.transcribe_voice_note, store.get_media_path, force, dry,
    )
    i_new, i_cached, i_failed = _process(
        "image", store.images, perception.image_cache_path,
        perception.perceive_image, store.get_media_path, force, dry,
    )

    verb = "would process" if dry else "newly processed"
    print()
    print(f"audio : {a_new} {verb}, {a_cached} cached, {a_failed} failed  ({len(store.voice_notes)} total)")
    print(f"images: {i_new} {verb}, {i_cached} cached, {i_failed} failed  ({len(store.images)} total)")
    if not dry:
        print()
        print_spend_summary()
    return 1 if (a_failed or i_failed) else 0


if __name__ == "__main__":
    sys.exit(main(force="--force" in sys.argv, dry="--dry" in sys.argv))
