from pathlib import Path
import pickle
import sys

import pytest
import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import ChunkStorageMetadata, MetadataIndex

import audit_tensors
from test_audit_tensors import fixture


def test_original_real_missing_moment_reproduction_is_now_refused(tmp_path):
    checkpoint, export, config = fixture(tmp_path)
    path = checkpoint / '.metadata'
    with path.open('rb') as stream:
        metadata = pickle.load(stream)
    key = 'app.optimizers.state.weight.exp_avg'
    metadata.state_dict_metadata[key].chunks = []
    metadata.storage_data = {index: value for index, value in metadata.storage_data.items() if index.fqn != key}
    with path.open('wb') as stream:
        pickle.dump(metadata, stream)
    with pytest.raises(ValueError, match='metadata/storage key population differs|no saved chunks'):
        audit_tensors.audit(checkpoint, export, config, lambda row: None)


def test_native_no_write_cannot_report_finite_tensors(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    monkeypatch.setattr(audit_tensors, 'load', lambda *args, **kwargs: None)
    rows = []
    report = audit_tensors.audit(*args, rows.append)
    assert report['status'] == 'failed'
    assert len(report['failed_tensors']) == len(rows) == 6
    assert all(row['dcp']['nonfinite_elements'] == row['dcp']['elements'] for row in rows)


def test_general_three_dimensional_chunk_partition_is_supported(tmp_path):
    checkpoint, _, _ = fixture(tmp_path)
    metadata = FileSystemReader(checkpoint).read_metadata()
    key = 'app.optimizers.state.weight.exp_avg'
    spec = metadata.state_dict_metadata[key]
    old = next(value for index, value in metadata.storage_data.items() if index.fqn == key)
    metadata.storage_data = {index: value for index, value in metadata.storage_data.items() if index.fqn != key}
    spec.size = torch.Size([4, 3, 6])
    spec.chunks = [ChunkStorageMetadata(offsets=torch.Size([a, 0, b]), sizes=torch.Size([2, 3, 3]))
                   for a in (0, 2) for b in (0, 3)]
    for number, chunk in enumerate(spec.chunks):
        metadata.storage_data[MetadataIndex(key, chunk.offsets, number)] = old
    assert audit_tensors.validate_chunk_coverage(metadata) > 4
    spec.chunks[0].sizes = torch.Size([2, 3, 4])
    with pytest.raises(ValueError, match='Overlapping saved chunks'):
        audit_tensors.validate_chunk_coverage(metadata)


def test_late_directory_symlink_is_refused_even_without_extra_files(tmp_path):
    checkpoint, export, config = fixture(tmp_path)
    empty = tmp_path / 'empty'
    empty.mkdir()
    changed = False
    def emit(row):
        nonlocal changed
        if not changed:
            (export / 'late-empty-directory').symlink_to(empty, target_is_directory=True)
            changed = True
    with pytest.raises(ValueError, match='Symlink added during audit'):
        audit_tensors.audit(checkpoint, export, config, emit)
