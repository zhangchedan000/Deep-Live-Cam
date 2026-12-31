"""Keep tests from writing settings into the source folder.

Off Windows the app's data folder is the code folder; point it at a
throwaway folder before any test imports modules.appdata.
"""

import os
import tempfile

os.environ.setdefault("DLC_DATA_DIR", tempfile.mkdtemp(prefix="dlc-tests-"))
