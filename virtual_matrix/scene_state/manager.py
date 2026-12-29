"""Scene state management – represents environment configuration."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
import uuid

@dataclass
class SceneObject:
    name: str
    position: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    dimensions: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1])
    type: str = "object"
    obstacle: bool = False
    observed_timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    confidence: float = 1.0

@dataclass
class SceneRevision:
    revision_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    objects: Dict[str, SceneObject] = field(default_factory=dict)
    changes_summary: List[str] = field(default_factory=list)
    uncertainty_flags: List[str] = field(default_factory=list)

class SceneState:
    """Manages environment representation and tracks revisions."""
    
    def __init__(self):
        self.current_revision = SceneRevision()
        self.revision_history: List[SceneRevision] = []
        self.objects: Dict[str, SceneObject] = {}
    
    def update_object(self, name: str, position: List[float] = None, 
                     orientation: List[float] = None, obstacle: bool = False):
        """Update an object's state in the scene."""
        now = datetime.now().isoformat()
        if name not in self.objects:
            self.objects[name] = SceneObject(name=name, observed_timestamp=now)
        
        obj = self.objects[name]
        if position is not None:
            obj.position = position
        if orientation is not None:
            obj.orientation = orientation
        if obstacle:
            obj.obstacle = True
        
        obj.observed_timestamp = now
    
    def commit_revision(self, summary: str = "default") -> SceneRevision:
        """Save current scene state as new revision."""
        rev = SceneRevision(
            timestamp=datetime.now().isoformat(),
            changes_summary=[summary],
            uncertainty_flags=[]
        )
        rev.objects = {k: SceneObject(**v.__dict__) for k, v in self.objects.items()} if self.objects else {}
        self.revision_history.append(rev)
        self.current_revision = rev
        return rev
    
    def compare_with_revision(self, rev: SceneRevision) -> Dict:
        """Compare current state with a specific revision."""
        differences = {
            "objects_added": [],
            "objects_removed": [],
            "objects_moved": [],
            "obstacles_changed": []
        }
        
        current_names = set(self.objects.keys())
        rev_names = set(rev.objects.keys())
        
        differences["objects_added"] = list(current_names - rev_names)
        differences["objects_removed"] = list(rev_names - current_names)
        
        for name in current_names & rev_names:
            curr = self.objects[name]
            prev = rev.objects[name]
            dist = sum((a - b)**2 for a, b in zip(curr.position, prev.position))**0.5
            if dist > 0.05:  # More than 5cm movement
                differences["objects_moved"].append({
                    "name": name,
                    "old_pos": prev.position,
                    "new_pos": curr.position,
                    "distance": round(dist, 3)
                })
        
        for name in current_names:
            if self.objects[name].obstacle != self.objects.get(name) and \
               (name in rev.objects and self.objects[name].obstacle != rev.objects[name].obstacle):
                differences["obstacles_changed"].append(name)
        
        return differences
    
    def get_scene_snapshot(self) -> Dict:
        """Get complete snapshot of current scene."""
        return {
            "revision": self.current_revision.revision_id,
            "timestamp": self.current_revision.timestamp,
            "objects": {k: v.__dict__ for k, v in self.objects.items()},
            "change_summary": self.current_revision.changes_summary
        }

if __name__ == "__main__":
    ss = SceneState()
    ss.update_object("target", [0.5, 0.0, 0.5])
    rev = ss.commit_revision("Target placed")
    print(f"Created revision: {rev.revision_id}")
