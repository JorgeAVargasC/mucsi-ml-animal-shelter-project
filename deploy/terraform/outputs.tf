output "url" {
  description = "URL pública de la app."
  value       = "https://${azurerm_container_app.main.ingress[0].fqdn}"
}
