"""Single source of truth for the generated OEL city."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import MEMBERS
from oel_instance import make_instance, make_project_extension

def load_city():
    ids = [cms for _, cms in MEMBERS]
    oel, grid = make_instance(ids[:3])
    # The supplied generator's OEL entry point accepts three IDs. The project
    # extension accepts any list; use all four for project-specific settings.
    return {'oel_instance': oel, 'project_extension': make_project_extension(ids), 'grid': grid, 'members': MEMBERS}
