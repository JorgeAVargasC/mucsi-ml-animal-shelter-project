variable "subscription_id" {
  description = "ID de la suscripción de Azure (az account show --query id -o tsv)."
  type        = string
}

variable "location" {
  description = "Región de Azure. Azure for Students solo permite: francecentral, denmarkeast, belgiumcentral, switzerlandnorth y germanywestcentral."
  type        = string
  default     = "francecentral"
}

variable "name" {
  description = "Nombre base de los recursos."
  type        = string
  default     = "animal-shelter"
}

variable "image" {
  description = "Imagen publicada en GHCR (pública), por ejemplo ghcr.io/usuario/animal-shelter-app:1"
  type        = string
}

variable "tracking_user" {
  description = "Usuario compartido del login de Nginx."
  type        = string
}

variable "tracking_password" {
  description = "Contraseña compartida del login de Nginx."
  type        = string
  sensitive   = true
}

variable "cpu" {
  description = "vCPU de la réplica."
  type        = number
  default     = 2.5
}

variable "memory" {
  description = "Memoria de la réplica. La app usa unos 4.4 GiB."
  type        = string
  default     = "5Gi"
}

variable "budget_email" {
  description = "Correo para la alerta de presupuesto. Vacío = no crear alerta."
  type        = string
  default     = ""
}

variable "budget_amount" {
  description = "Presupuesto mensual (en la moneda de la suscripción) que dispara la alerta al 80 %."
  type        = number
  default     = 5
}

variable "cors_allowed_origins" {
  description = "Orígenes (frontends) que pueden llamar a la API desde el navegador."
  type        = list(string)
  default     = ["https://mucsi-animal-shelter.vercel.app"]
}
