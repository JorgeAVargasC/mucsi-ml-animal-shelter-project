# Infraestructura en Azure: grupo de recursos + entorno + una Container App (escala a cero).
# Terraform no construye la imagen: debe estar ya publicada en GHCR (ver DEPLOYMENT_GUIDE.md).

terraform {
  required_version = ">= 1.5"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}
  subscription_id = var.subscription_id
  # Los proveedores (Microsoft.App, Microsoft.OperationalInsights) se registran a mano con az; ver la guía.
  resource_provider_registrations = "none"
}

resource "azurerm_resource_group" "main" {
  name     = "rg-${var.name}"
  location = var.location
}

# Los logs son necesarios para depurar. Se limita lo que se guarda para no salirse del tramo gratuito.
resource "azurerm_log_analytics_workspace" "main" {
  name                = "log-${var.name}"
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 0.5
}

resource "azurerm_container_app_environment" "main" {
  name                       = "env-${var.name}"
  location                   = azurerm_resource_group.main.location
  resource_group_name        = azurerm_resource_group.main.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.main.id

  # Perfil por defecto de Azure (pago por uso). Se escribe para que Terraform no lo vea como una diferencia.
  workload_profile {
    name                  = "Consumption"
    workload_profile_type = "Consumption"
  }
}

resource "azurerm_container_app" "main" {
  name                         = var.name
  resource_group_name          = azurerm_resource_group.main.name
  container_app_environment_id = azurerm_container_app_environment.main.id
  revision_mode                = "Single"
  workload_profile_name        = "Consumption"

  secret {
    name  = "tracking-password"
    value = var.tracking_password
  }

  template {
    min_replicas = 0 # se apaga solo cuando nadie lo usa
    max_replicas = 1

    # Valores por defecto de Azure, escritos para que Terraform no los vea como diferencias.
    # La regla HTTP es la que despierta la app cuando llega una petición.
    cooldown_period_in_seconds  = 300
    polling_interval_in_seconds = 30

    http_scale_rule {
      name                = "http-scaler"
      concurrent_requests = "10"
    }

    container {
      name   = "app"
      image  = var.image
      cpu    = var.cpu
      memory = var.memory

      env {
        name  = "TRACKING_USER"
        value = var.tracking_user
      }
      env {
        name        = "TRACKING_PASSWORD"
        secret_name = "tracking-password"
      }
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8080
    transport        = "http"

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }

    # CORS en el ingress de Azure: responde a las peticiones OPTIONS (preflight) antes de llegar a Nginx,
    # que las rechazaría con 401 por el login, y añade las cabeceras CORS a las respuestas.
    # Incluye el propio dominio de la app: el ingress rechaza (403) cualquier petición con credenciales
    # cuyo Origin no esté en la lista, y la UI de MLflow envía Origin en sus POST (p. ej. runs/search).
    cors {
      allowed_origins = distinct(concat(
        ["https://${var.name}.${azurerm_container_app_environment.main.default_domain}"],
        var.cors_allowed_origins,
      ))
      allowed_methods           = ["GET", "POST", "OPTIONS"]
      allowed_headers           = ["Content-Type", "Authorization"]
      allow_credentials_enabled = true
      max_age_in_seconds        = 3600
    }
  }
}

# Alerta de presupuesto (opcional: solo si se indica un correo).
resource "azurerm_consumption_budget_resource_group" "main" {
  count             = var.budget_email == "" ? 0 : 1
  name              = "budget-${var.name}"
  resource_group_id = azurerm_resource_group.main.id
  amount            = var.budget_amount
  time_grain        = "Monthly"

  time_period {
    start_date = formatdate("YYYY-MM-01'T'00:00:00'Z'", timestamp())
  }

  notification {
    enabled        = true
    threshold      = 80
    operator       = "GreaterThan"
    contact_emails = [var.budget_email]
  }

  lifecycle {
    ignore_changes = [time_period]
  }
}
