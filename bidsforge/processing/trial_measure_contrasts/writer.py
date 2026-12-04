import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from bidsforge.bids.matching import shared_entities
from bidsforge.processing.base import BaseProcessingWriter

from .inputs import source_name


class TrialMeasureContrastsWriter(BaseProcessingWriter):
    def get_output_path(self, group):
        files = group.all_files
        sources = json.dumps(sorted(source_name(f.path) for f in files))
        token = hashlib.sha256(sources.encode()).hexdigest()[:12]
        shared = shared_entities(files)
        if shared.get("subject") or shared.get("sub"):
            path = self._build_output_path(shared)
        else:
            directory = self.params.bids_root / "derivatives" / self.params.pipeline_label
            path = directory / f"desc-{self.params.output_description}_{self.params.output_suffix}.tsv"
        stem, suffix = path.name.rsplit("_", 1)
        return path.with_name(f"{stem}{token}_{suffix}")

    def write(self, result):
        path = self.get_output_path(result.source_group)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._write_data(result, path)
        return path

    def _write_data(self, result, output_path):
        audit_path = output_path.with_name(output_path.stem + "_audit.tsv")
        metadata = dict(result.metadata, audit_file=audit_path.name,
                        columns=result.contrasts.columns.tolist(), audit_columns=result.audit.columns.tolist())
        with TemporaryDirectory(dir=output_path.parent) as tmp:
            stage = Path(tmp)
            result.contrasts.to_csv(stage / output_path.name, sep="\t", index=False, na_rep="n/a")
            result.audit.to_csv(stage / audit_path.name, sep="\t", index=False, na_rep="n/a")
            sidecar = output_path.with_suffix(".json")
            (stage / sidecar.name).write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                        allow_nan=False), encoding="utf-8")
            for target in (audit_path, sidecar, output_path):
                (stage / target.name).replace(target)
