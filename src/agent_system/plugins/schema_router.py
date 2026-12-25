"""The FastAPI routes of a web plugin from the ``web_ui.endpoints`` of its ``schema.yaml``."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional
from fastapi import APIRouter
from fastapi.responses import Response, HTMLResponse, JSONResponse

logger = logging.getLogger(__name__)


class SchemaRouterGenerator:
    """Builds a router from endpoint definitions such as::

        web_ui:
          endpoints:
            - path: "/dashboard"
              method: "GET"             # the default
              handler: "get_dashboard"  # a method of the handler class
              response_type: "html"     # html, json (the default), text or response
              description: "Main dashboard"
    """
    
    def __init__(
        self,
        plugin_name: str,
        schema: Dict[str, Any],
        handler_class: Any,
        prefix: Optional[str] = None
    ):
        """``schema``: the rendered schema.yaml. ``handler_class``: the instance with the handler methods. ``prefix``:
        of the URLs, ``/plugins/{plugin_name}`` by default."""
        self.plugin_name = plugin_name
        self.schema = schema
        self.handler_class = handler_class
        self.prefix = prefix or f"/plugins/{plugin_name}"
        
        web_ui = schema.get('web_ui', {})
        self.endpoints = web_ui.get('endpoints', [])
        
        logger.debug(
            f"SchemaRouterGenerator initialized for {plugin_name} "
            f"with {len(self.endpoints)} endpoints"
        )
    
    def generate_router(self) -> APIRouter:
        """The router with every endpoint of the schema; RuntimeError for one without a handler, or whose handler the
        class does not have."""
        router = APIRouter(prefix=self.prefix)
        
        if not self.endpoints:
            logger.warning(
                f"No endpoints defined in schema for {self.plugin_name}. "
                "Add 'web_ui.endpoints' section to schema.yaml or use manual routing."
            )
            return router
        
        for endpoint_def in self.endpoints:
            self._register_endpoint(router, endpoint_def)
        
        logger.info(
            f"Generated {len(self.endpoints)} routes for {self.plugin_name}"
        )
        return router
    
    def _register_endpoint(
        self,
        router: APIRouter,
        endpoint_def: Dict[str, Any]
    ) -> None:
        path = endpoint_def.get('path', '/')
        method = endpoint_def.get('method', 'GET').upper()
        handler_name = endpoint_def.get('handler')
        response_type = endpoint_def.get('response_type', 'json')
        description = endpoint_def.get('description', '')
        
        if not handler_name:
            raise RuntimeError(
                f"Missing 'handler' in endpoint definition for {path} "
                f"in {self.plugin_name} schema. Add 'handler: method_name' to endpoint."
            )
        
        if not hasattr(self.handler_class, handler_name):
            raise RuntimeError(
                f"Handler method '{handler_name}' not found in {self.handler_class.__class__.__name__} "
                f"for endpoint {method} {path} in {self.plugin_name}. "
                f"Add method: async def {handler_name}(self, request: Request) -> Response"
            )
        
        handler_method = getattr(self.handler_class, handler_name)
        
        response_class = self._get_response_class(response_type)
        
        route_decorator = self._get_route_decorator(router, method)
        
        route_decorator(
            path,
            response_class=response_class,
            description=description,
            name=handler_name
        )(handler_method)
        
        logger.debug(
            f"Registered route: {method} {self.prefix}{path} -> {handler_name}()"
        )
    
    def _get_response_class(self, response_type: str):
        """The response class of a ``response_type``; a plain Response for one it does not know."""
        response_classes = {
            'html': HTMLResponse,
            'json': JSONResponse,
            'text': Response,
            'response': Response
        }
        return response_classes.get(response_type.lower(), Response)
    
    def _get_route_decorator(self, router: APIRouter, method: str) -> Callable:
        """The router's decorator for *method*; ValueError for one it does not support."""
        method_map = {
            'GET': router.get,
            'POST': router.post,
            'PUT': router.put,
            'DELETE': router.delete,
            'PATCH': router.patch
        }
        
        if method not in method_map:
            raise ValueError(
                f"Unsupported HTTP method '{method}' in {self.plugin_name} schema. "
                f"Supported methods: {list(method_map.keys())}"
            )
        
        return method_map[method]


def create_schema_router(
    plugin_name: str,
    schema: Dict[str, Any],
    handler_class: Any,
    prefix: Optional[str] = None
) -> APIRouter:
    """The router of a web plugin, for its ``get_web_router()`` (arguments: ``SchemaRouterGenerator``)::

        create_schema_router(plugin_name=self.name, schema=self.get_schema_data(), handler_class=self)
    """
    generator = SchemaRouterGenerator(
        plugin_name=plugin_name,
        schema=schema,
        handler_class=handler_class,
        prefix=prefix
    )
    return generator.generate_router()
