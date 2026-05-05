# src/app_portal/user_persona.py
"""
Persona-Based Data Access Layer for Śauca.AI.

This module manages user personas and their associated database contexts.
It ensures that Snowflake connections are automatically configured with
the correct databases, schemas, and warehouses based on the user's role
within the organization.
"""


### 1. Define the Persona Class and User Data
class DataPersona:
    """
    Represents a user's saved data access context and preferences.

    Encapsulates specific Snowflake environment settings (DB, Schema, Warehouse)
    to provide a "one-click" experience for different technical roles.
    """

    def __init__(self, name, db, schema, warehouse, tables=None):
        """
        Initializes a DataPersona with environment-specific parameters.

        Args:
            name (str): Friendly name of the persona (e.g., 'Data Engineer').
            db (str): Default Snowflake database.
            schema (str): Default Snowflake schema.
            warehouse (str): Dedicated compute warehouse for the persona.
            tables (list, optional): Frequently accessed tables for this role.
        """
        self.name = name
        self.default_db = db
        self.default_schema = schema
        self.default_warehouse = warehouse
        self.favorite_tables = tables if tables is not None else []

    def __str__(self):
        """Returns a string representation of the persona's context."""
        return f"Persona: {self.name} | DB: {self.default_db} | Schema: {self.default_schema}"


class UserSession:
    """
    Manages the active session and associated persona for a logged-in user.

    Acts as the bridge between the authentication layer and the data
    science modules, providing the necessary context for queries and
    data ingestion.
    """

    def __init__(self, username, persona):
        """
        Initializes an active user session with a specific persona.

        Args:
            username (str): The login identifier for the user.
            persona (DataPersona): The specific context to load for this session.
        """
        self.username = username
        self.active_persona = persona
        print(f"User **{self.username}** logged in. Persona loaded: {self.active_persona.name}")

    def get_persona_context(self):
        """
        Extracts the core connection parameters required for data operations.

        Returns:
            dict: A mapping of Snowflake connection parameters and favorite tables.
        """
        return {
            "database": self.active_persona.default_db,
            "schema": self.active_persona.default_schema,
            "warehouse": self.active_persona.default_warehouse,
            "favorite_tables": self.active_persona.favorite_tables,
        }


# --- Mock Persona Data (Typically loaded from a database) ---
# This dictionary simulates a registry of available roles within the platform.
PERSONAS_DB = {
    "Analyst": DataPersona(
        name="Marketing Analyst",
        db="MARKETING_DB",
        schema="Q3_REPORTS",
        warehouse="ANALYST_WH",
        tables=["USER_SESSIONS", "CAMPAIGN_PERFORMANCE"],
    ),
    "Engineer": DataPersona(
        name="Data Engineer",
        db="RAW_DATA_LAKE",
        schema="STAGING",
        warehouse="INGESTION_WH",
        tables=["LOG_FILES", "API_SOURCES"],
    ),
}


### 2. Function to Apply Persona Context


def connect_to_snowflake(user_session, module_name):
    """
    Initializes a Snowflake connection using persona-derived parameters.

    Automates the 'USE DATABASE' and 'USE WAREHOUSE' steps by pre-filling
    connection parameters, reducing manual configuration errors for
    different workflows.

    Args:
        user_session (UserSession): The active session object for the user.
        module_name (str): The name of the module initiating the connection.

    Returns:
        bool: True if parameters were successfully resolved and applied.
    """
    context = user_session.get_persona_context()

    print(f"\n--- Initializing **{module_name}** Module ---")
    print(f"Connecting to Snowflake using persona: **{user_session.active_persona.name}**")

    # 1. Automatically apply connection details from the persona context
    conn_params = {
        "user": user_session.username,
        "database": context["database"],
        "schema": context["schema"],
        "warehouse": context["warehouse"],
    }

    print("\n✅ Connection Parameters (Pre-filled):")
    for key, value in conn_params.items():
        if key not in ["user"]:  # Privacy: Avoid printing user-specific login info
            print(f"    - {key.title()}: {value}")

    # 2. Provide quick-access tables relevant to the specific persona
    print("\n💡 Quick Access Tables for this Persona:")
    if context["favorite_tables"]:
        for table in context["favorite_tables"]:
            print(f"    - {table}")
    else:
        print("    - No favorite tables defined.")

    return True  # Connection simulation successful
