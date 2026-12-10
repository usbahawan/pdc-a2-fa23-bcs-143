#!/bin/bash
# EC2 user-data for instance "fa23-bcs-143-jenkins-app" (Ubuntu 24.04, t3.medium, 30 GB gp3)
# Installs Docker, Jenkins (LTS WAR as a systemd service, port 8080) + plugins, Kaggle CLI, 4 GB swap.
set -eux
exec > /var/log/fa23-bcs-143-setup.log 2>&1
export DEBIAN_FRONTEND=noninteractive

if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
apt-get update
apt-get install -y openjdk-21-jre-headless fontconfig docker.io git curl jq python3 python3-venv unzip
systemctl enable --now docker

python3 -m venv /opt/kaggle
/opt/kaggle/bin/pip install -q --upgrade pip kaggle six
ln -sf /opt/kaggle/bin/kaggle /usr/local/bin/kaggle

id jenkins || useradd -r -m -d /var/lib/jenkins -s /bin/bash jenkins
usermod -aG docker jenkins
mkdir -p /opt/jenkins /var/lib/jenkins/plugins /var/lib/jenkins/.ssh
curl -fsSL -o /opt/jenkins/jenkins.war https://get.jenkins.io/war-stable/latest/jenkins.war
PM_URL=$(curl -fsSL https://api.github.com/repos/jenkinsci/plugin-installation-manager-tool/releases/latest \
          | jq -r '.assets[].browser_download_url' | grep -E '\.jar$' | head -n 1)
curl -fsSL -o /opt/jenkins/plugin-manager.jar "$PM_URL"
java -jar /opt/jenkins/plugin-manager.jar --war /opt/jenkins/jenkins.war -d /var/lib/jenkins/plugins \
     --plugins git github credentials-binding configuration-as-code timestamper

# admin password (read it with: sudo cat /var/lib/jenkins/admin-password)
[ -f /var/lib/jenkins/admin-password ] || head -c 24 /dev/urandom | base64 | tr -d '/+=\n' > /var/lib/jenkins/admin-password
chmod 600 /var/lib/jenkins/admin-password

cat > /var/lib/jenkins/casc.yaml <<'CASC'
jenkins:
  systemMessage: "PDC Assignment-2 | FA23-BCS-143 | Food-101 retraining pipeline (Kaggle T4 x2 -> Docker -> EC2)"
  numExecutors: 2
  securityRealm:
    local:
      allowsSignup: false
      users:
        - id: "admin"
          name: "FA23-BCS-143 admin"
          password: "${readFile:/var/lib/jenkins/admin-password}"
  authorizationStrategy:
    loggedInUsersCanDoAnything:
      allowAnonymousRead: true
security:
  gitHostKeyVerificationConfiguration:
    sshHostKeyVerificationStrategy: "knownHostsFileVerificationStrategy"
CASC

# SSH deploy key so Jenkins can clone the private GitHub repo
[ -f /var/lib/jenkins/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N '' -C fa23-bcs-143-jenkins -f /var/lib/jenkins/.ssh/id_ed25519
ssh-keyscan -t ed25519,rsa,ecdsa github.com > /var/lib/jenkins/.ssh/known_hosts
chown -R jenkins:jenkins /var/lib/jenkins /opt/jenkins
chmod 700 /var/lib/jenkins/.ssh

cat > /etc/systemd/system/jenkins.service <<'UNIT'
[Unit]
Description=Jenkins (fa23-bcs-143)
After=network-online.target docker.service
Wants=network-online.target

[Service]
User=jenkins
Group=jenkins
Environment=JENKINS_HOME=/var/lib/jenkins
Environment=CASC_JENKINS_CONFIG=/var/lib/jenkins/casc.yaml
Environment=APP_URL=http://localhost:8000
ExecStart=/usr/bin/java -Xmx1g -Djava.awt.headless=true -Djenkins.install.runSetupWizard=false -jar /opt/jenkins/jenkins.war --httpPort=8080
Restart=always
SupplementaryGroups=docker

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now jenkins
echo "SETUP COMPLETE"
