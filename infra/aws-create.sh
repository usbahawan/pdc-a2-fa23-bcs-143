cat > ~/fa23.sh <<'FA23ALL'
# ===== FA23-BCS-143 AWS setup (safe to run again: reuses what already exists) =====
set -e; export AWS_DEFAULT_REGION=us-east-1; P=fa23-bcs-143
echo "[1/6] key pair"
aws ec2 describe-key-pairs --key-names $P-key >/dev/null 2>&1 || aws ec2 import-key-pair --key-name $P-key --public-key-material "$(echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIEO0OmK8I+oBmVDhlpKn2rzo+OGy7saqltTCxqP18PoP fa23-bcs-143' | base64 -w0)" >/dev/null
echo "[2/6] security group"
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
echo "  default VPC: $VPC"
SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=$P-sg --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --group-name $P-sg --description "fa23-bcs-143 Jenkins + app" --vpc-id $VPC --query GroupId --output text)
  aws ec2 create-tags --resources $SG --tags Key=Name,Value=$P-sg
fi
for PORT in 22 8080 8000; do aws ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port $PORT --cidr 0.0.0.0/0 >/dev/null 2>&1 || true; done
echo "  $SG"
echo "[3/6] Ubuntu 24.04 AMI"
AMI=$(aws ssm get-parameters --names /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id --query 'Parameters[0].Value' --output text)
echo "  $AMI"
cat > /tmp/$P-userdata.sh <<'USERDATA'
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
USERDATA
echo "[4/6] instance"
IID=$(aws ec2 describe-instances --filters Name=tag:Name,Values=$P-jenkins-app Name=instance-state-name,Values=pending,running,stopped --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$IID" = "None" ]; then
  FREE=$(aws ec2 describe-instance-types --filters Name=free-tier-eligible,Values=true --query 'InstanceTypes[].InstanceType' --output text | tr '\t' ' ')
  TYPE=""
  for T in m7i-flex.large c7i-flex.large t3.medium t3.small; do echo " $FREE " | grep -q " $T " && { TYPE=$T; break; }; done
  [ -z "$TYPE" ] && TYPE=m7i-flex.large
  echo "  free-tier types: $FREE"; echo "  using: $TYPE"
  IID=$(aws ec2 run-instances --image-id $AMI --instance-type $TYPE --key-name $P-key --security-group-ids $SG \
    --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
    --user-data file:///tmp/$P-userdata.sh \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$P-jenkins-app}]" "ResourceType=volume,Tags=[{Key=Name,Value=$P-disk}]" \
    --query 'Instances[0].InstanceId' --output text)
fi
echo "  $IID (waiting until running...)"
aws ec2 wait instance-running --instance-ids $IID
echo "[5/6] elastic IP"
ALLOC=$(aws ec2 describe-addresses --filters Name=tag:Name,Values=$P-eip --query 'Addresses[0].AllocationId' --output text)
if [ "$ALLOC" = "None" ]; then
  ALLOC=$(aws ec2 allocate-address --domain vpc --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=$P-eip}]" --query AllocationId --output text)
fi
aws ec2 associate-address --instance-id $IID --allocation-id $ALLOC >/dev/null
echo "[6/6] done"
echo "INSTANCE=$IID  PUBLIC_IP=$(aws ec2 describe-addresses --allocation-ids $ALLOC --query 'Addresses[0].PublicIp' --output text)"
FA23ALL
bash ~/fa23.sh
