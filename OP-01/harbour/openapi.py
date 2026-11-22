"""OpenAPI description and interactive docs page for the Harbour HTTP service.

Served by ``service.py`` at ``GET /openapi.json`` and ``GET /docs``. The docs
page loads Swagger UI from a CDN, so the browser (not the service) needs
internet access; the service itself stays standard library only.
"""

from __future__ import annotations

from typing import Any

SWAGGER_UI_VERSION = "5.17.14"

SPEC: dict[str, Any] = {
    "openapi": "3.0.3",
    "info": {
        "title": "Harbour",
        "version": "1.0",
        "description": (
            "Loan-servicing agent. POST a customer message to /case and the agent "
            "resolves it with the backend tools, returning a summary and the actions taken."
        ),
    },
    "paths": {
        "/case": {
            "post": {
                "summary": "Handle one servicing case",
                "operationId": "handleCase",
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {"$ref": "#/components/schemas/CaseRequest"},
                            "example": {
                                "case_id": "c_0001",
                                "customer_id": "cu_027",
                                "loan_id": "ln_028",
                                "message": (
                                    "Hi, there's a late payment charge of Rs 750 on my loan "
                                    "(fe_017). The salary credit was two days late. Can you "
                                    "take it off? Last four of my mobile is 2930."
                                ),
                            },
                        }
                    },
                },
                "responses": {
                    "200": {
                        "description": "Case handled",
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/CaseResponse"}
                            }
                        },
                    },
                    "400": {
                        "description": "Body is not a JSON object (or empty / over 64 KB), or required fields are missing",
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Error"}}
                        },
                    },
                    "500": {
                        "description": "The agent or backend raised an error",
                        "content": {
                            "application/json": {"schema": {"$ref": "#/components/schemas/Error"}}
                        },
                    },
                },
            }
        },
        "/healthz": {
            "get": {
                "summary": "Liveness check",
                "operationId": "healthz",
                "responses": {
                    "200": {
                        "description": "Service is up",
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {"ok": {"type": "boolean"}},
                                },
                                "example": {"ok": True},
                            }
                        },
                    }
                },
            }
        },
    },
    "components": {
        "schemas": {
            "CaseRequest": {
                "type": "object",
                "required": ["case_id", "customer_id", "message"],
                "properties": {
                    "case_id": {"type": "string", "example": "c_0001"},
                    "customer_id": {"type": "string", "example": "cu_027"},
                    "loan_id": {"type": "string", "nullable": True, "example": "ln_028"},
                    "message": {"type": "string", "description": "The customer's free-text request"},
                },
            },
            "CaseResponse": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "actions_taken": {"type": "array", "items": {}},
                    "trace_id": {"type": "string"},
                },
            },
            "Error": {
                "type": "object",
                "properties": {"error": {"type": "string"}},
            },
        }
    },
}

DOCS_HTML = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Harbour API</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@{SWAGGER_UI_VERSION}/swagger-ui-bundle.js"></script>
  <script>
    window.ui = SwaggerUIBundle({{
      url: "/openapi.json",
      dom_id: "#swagger-ui",
      tryItOutEnabled: true
    }});
  </script>
</body>
</html>
"""
