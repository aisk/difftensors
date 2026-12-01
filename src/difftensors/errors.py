class DifftensorsError(Exception):
    pass


class ParentNotFoundError(DifftensorsError, FileNotFoundError):
    """No file matching the parent of a diff could be found."""


class ParentMismatchError(DifftensorsError, ValueError):
    """An explicitly given base does not match the parent recorded in a diff."""


class IntegrityError(DifftensorsError, ValueError):
    """Restored data does not match the recorded hash."""
