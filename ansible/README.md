# Ansible: monitoring tools in every container

Run on the Docker host (the EC2 instance) while the stack is up (`docker compose ps` shows 3 containers).

```bash
sudo apt-get install -y ansible                    # Ubuntu's ansible package includes community.docker
ansible-galaxy collection install community.docker # only if the collection is missing
sudo ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml   # first run: changed=1 per container
sudo ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml   # second run: changed=0 (idempotent)
sudo ansible -i ansible/inventory.ini app_containers -m raw -a "htop --version"  # ad-hoc check
```

`sudo` is needed because the playbook talks to the Docker socket. Save the terminal output of both runs as
evidence (for example with `| tee ansible/run_output.txt`).
