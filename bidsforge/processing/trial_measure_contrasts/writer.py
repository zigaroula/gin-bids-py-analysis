import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from bidsforge.bids.matching import shared_entities
from bidsforge.processing.base import BaseProcessingWriter

from .inputs import measure_dataset_root, source_name


def _publish_manifest(staged, destination):
    # Concurrent replacements or a reader can briefly hold the Windows directory entry.
    for delay in (0.01, 0.025, 0.05, 0.1):
        try:
            staged.replace(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(delay)
    staged.replace(destination)


class TrialMeasureContrastsWriter(BaseProcessingWriter):
    def _logical_path(self, group, root):
        files = group.all_files
        sources = json.dumps(sorted(source_name(f.path, root) for f in files))
        token = hashlib.sha256(sources.encode()).hexdigest()[:12]
        shared = shared_entities(files)
        if shared.get("subject") or shared.get("sub"):
            path = self._build_output_path(shared)
        else:
            directory = self.params.bids_root / "derivatives" / self.params.pipeline_label
            path = directory / f"desc-{self.params.output_description}_{self.params.output_suffix}.tsv"
        stem, suffix = path.name.rsplit("_", 1)
        return path.with_name(f"{stem}{token}_{suffix}")

    def get_output_path(self, group):
        root = measure_dataset_root(group.primary.path)
        path = self._logical_path(group, root)
        try:
            manifest = path.with_suffix(".current.json").read_text(encoding="utf-8")
        except FileNotFoundError:
            # Before versioned publication the TSV itself was the entry point.
            legacy = self._logical_path(group, None)
            return legacy if legacy.is_file() else path
        version = json.loads(manifest)["version"]
        if not isinstance(version, str) or len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
            raise ValueError(f"Invalid contrast version for {path.name}.")
        published = path.parent / ".versions" / version / path.name
        for required in (published, published.with_suffix(".json"), published.with_stem(published.stem + "_audit")):
            if not required.is_file():
                raise FileNotFoundError(f"Incomplete published contrast version: {required}")
        return published

    def write(self, result):
        group = result.source_group
        path = self._logical_path(group, measure_dataset_root(group.primary.path))
        path.parent.mkdir(parents=True, exist_ok=True)
        return self._write_data(result, path)

    def _write_data(self, result, output_path):
        audit_path = output_path.with_name(output_path.stem + "_audit.tsv")
        metadata = dict(result.metadata, audit_file=audit_path.name,
                        columns=result.contrasts.columns.tolist(), audit_columns=result.audit.columns.tolist())
        with TemporaryDirectory(dir=output_path.parent) as tmp:
            stage = Path(tmp) / "tables"
            stage.mkdir()
            result.contrasts.to_csv(stage / output_path.name, sep="\t", index=False, na_rep="n/a")
            result.audit.to_csv(stage / audit_path.name, sep="\t", index=False, na_rep="n/a")
            sidecar = output_path.with_suffix(".json")
            (stage / sidecar.name).write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                        allow_nan=False), encoding="utf-8")
            # Hash each file separately so the version also captures their boundaries.
            digest = hashlib.sha256()
            for target in (output_path, audit_path, sidecar):
                content = hashlib.sha256()
                with (stage / target.name).open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        content.update(block)
                digest.update(content.digest())
            version = digest.hexdigest()
            snapshot = output_path.parent / ".versions" / version
            snapshot.parent.mkdir(exist_ok=True)
            try:
                stage.rename(snapshot)
            except OSError:
                if not snapshot.is_dir():
                    raise
            published = snapshot / output_path.name
            entry = {"version": version, "contrast_file": published.relative_to(output_path.parent).as_posix()}
            manifest = Path(tmp) / "current.json"
            manifest.write_text(json.dumps(entry), encoding="utf-8")
            _publish_manifest(manifest, output_path.with_suffix(".current.json"))
            return published
