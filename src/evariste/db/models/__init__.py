"""Every table. Importing this package registers them all on ``Base.metadata``."""
from evariste.db.models.account import ApiKey, AuditLog, Tenant, User
from evariste.db.models.chat import ChatTurn
from evariste.db.models.files import ChatFile
from evariste.db.models.graph import (AgentEpisode, AgentFlag, DiffusionState,
                                      EdgeAnnotation, GraphSnapshot, NodeAnnotation)
from evariste.db.models.project import Integration, Project, Repo
from evariste.db.models.team import ProjectGrant, ProjectMember, Team, TeamMember
from evariste.db.models.usage import (LlmUsage, ProjectDatabase, ProjectDbApproval, ProjectPreviewRecipes,
                                      ProjectRuntimes, ProjectSavings, ProjectTestDb, SavingsEntry,
                                      WorkspaceRevision)

__all__ = [
    "AgentEpisode", "AgentFlag", "ApiKey", "AuditLog", "ChatFile", "ChatTurn",
    "DiffusionState", "EdgeAnnotation", "GraphSnapshot", "Integration",
    "LlmUsage", "NodeAnnotation", "Project", "ProjectDatabase", "ProjectDbApproval", "ProjectGrant",
    "ProjectMember", "ProjectPreviewRecipes", "ProjectRuntimes",
    "ProjectSavings", "ProjectTestDb", "Repo", "SavingsEntry", "Team", "TeamMember", "Tenant", "User",
    "WorkspaceRevision",
]
