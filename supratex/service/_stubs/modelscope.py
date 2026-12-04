"""Stand-in so DiffSynth can import without modelscope installed. The service only loads local weights."""


def snapshot_download(*args, **kwargs):
    raise RuntimeError('modelscope downloads are disabled; SUPRA-Tex loads prepared local weights')
