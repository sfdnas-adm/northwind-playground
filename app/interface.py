import os
import re
from langchain_community.chat_models import ChatOllama
from langchain_community.graphs import Neo4jGraph
from langchain.chains import GraphCypherQAChain
from langchain.prompts import PromptTemplate
import gradio as gr
from dotenv import load_dotenv

load_dotenv()

#  Neo4j & Ollama Connection (from .env file)  
URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USER")
PASSWORD = os.getenv("NEO4J_PASSWORD")

OLLAMA_BASE  = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

print(f"Using llama3.2 from Ollama at {OLLAMA_BASE}")

#  Read-Only Validation Function
def is_read_only(q: str) -> bool:
    """Strict validation to ensure only read-only Cypher queries are executed."""
    # Allow specific schema queries needed by the system
    allowed_queries = [
        "SHOW CONSTRAINTS",
        "SHOW INDEXES",
        "CALL APOC.META.DATA()",
        "CALL DB.SCHEMA.VISUALIZATION()"
    ]
    
    normalized_q = " ".join(q.upper().split())
    for allowed in allowed_queries:
        if allowed in normalized_q:
            return True

    forbidden_terms = {
        # Write operations
        "CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP", 
        "LOAD", "COPY", "ALTER", "RENAME", "START",
        "COMMIT", "ROLLBACK", "FOREIGN", "INDEX", "CONSTRAINT",
        # Dangerous procedures
        "APOC.CREATE", "APOC.MERGE", "APOC.DELETE", "APOC.PERIODIC",
        "APOC.IMPORT", "APOC.EXPORT", "APOC.LOAD", "APOC.DO",
        # Admin functions
        "DBMS.", "SYSTEM.", "MANAGEMENT.", "USER.", "ROLE.",
        "PRIVILEGE", "ADMIN", "SHUTDOWN", "CONFIG"
    }

    for term in forbidden_terms:
        if term in normalized_q:
            return False

    patterns_to_block = [
        r"\(\s*:\s*\w+\s*\{\s*.+\s*\}\s*\)",
        r"\[\s*:\s*\w+\s*\{\s*.+\s*\}\s*\]",
        r"=\s*\{\s*.+\s*\}", 
        r"@\w+",
        r"CALL\s+\w+\.\w+\s*\("
    ]

    for pattern in patterns_to_block:
        if re.search(pattern, q, re.IGNORECASE):
            return False

    return True

# ReadOnlyGraph Class
class ReadOnlyGraph(Neo4jGraph):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Skip automatic schema refresh
        self._schema = ""
        
    def refresh_schema(self):
        #Override to use our predefined schema
        self._schema = schema_description
        return self._schema
        
    def query(self, cypher: str, params: dict = {}):
        # Allow schema queries during initialization
        if cypher.strip().upper() in ["SHOW CONSTRAINTS", "SHOW INDEXES"]:
            return []
            
        if not is_read_only(cypher):
            raise ValueError(f"Refusing to run non-read-only query:\n{cypher}")
        return super().query(cypher, params)

# ReadOnlyGraph Subclass
class ReadOnlyGraph(Neo4jGraph):
    def query(self, cypher: str, params: dict = {}):
        if not is_read_only(cypher):
            raise ValueError(
                "Please refrain from trying to use non-read-only queries:\n" + cypher
            )
        return super().query(cypher, params)

# Initialize ReadOnlyGraph  
graph = ReadOnlyGraph(
    url=URI,
    username=USER,
    password=PASSWORD,
)

# Initialize LLM 
llm = ChatOllama(
    base_url=OLLAMA_BASE,
    model=OLLAMA_MODEL,
    temperature=0
)

# Schema Description 
schema_description = """
Nodes:
- Product (productID, productName, unitPrice, unitsInStock)
- Category (categoryID, categoryName)
- Supplier (supplierID, companyName)
- Customer (customerID, companyName, contactName)
- Employee (employeeID, firstName, lastName)
- Order (orderID, orderDate, requiredDate, shippedDate, freight)
- Shipper (shipperID, companyName)

Relationships:
- (Product)-[:IN_CATEGORY]->(Category)
- (Product)-[:SUPPLIED_BY]->(Supplier)
- (Order)-[:CONTAINS {quantity, unitPrice, discount}]->(Product)
- (Customer)-[:PLACED]->(Order)
- (Employee)-[:PROCESSED]->(Order)
- (Order)-[:SHIPPED_VIA]->(Shipper)
"""

# Prompt Template 
prompt_template = PromptTemplate(
    input_variables=["schema", "query"],
    template="""
You are an expert Neo4j assistant.

Schema:
{schema}

Generate a Cypher query for the following question:
{query}
"""
)

# Build the Graph QA Chain 
graph_qa = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    prompt=prompt_template.partial(schema=schema_description),
    validate_cypher=True,         # validate Cypher
    return_intermediate_steps=True,
    allow_dangerous_requests=True,
    verbose=True
)


# Gradio Interface Function
def ask_neo4j(question):
    try:
        result = graph_qa.invoke({"query": question})
        return result["result"]

    except Exception as e:
        return f" Error: {str(e)}"

# Gradio App Setup
iface = gr.Interface(
    fn=ask_neo4j,
    inputs=gr.Textbox(lines=2, label="Ask about Northwind data"),
    outputs=gr.Textbox(label="Response from Neo4j"),
    title="LLM-powered Read-Only Graph Explorer",
    description="Ask natural-language questions about the Northwind dataset. All queries are enforced to be read-only."
)

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
