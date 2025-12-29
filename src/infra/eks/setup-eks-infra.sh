#!/bin/bash
set -e

# ReasonForge EKS Infrastructure Setup Script
# This script sets up ECR, IAM roles (IRSA), and ALB Ingress Controller

# Configuration
PROJECT_NAME="reasonforge"
ENVIRONMENT="dev"
REGION="us-east-1"
EKS_CLUSTER_NAME="reasonforge"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
print_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
print_error() { echo -e "${RED}[ERROR]${NC} $1"; }
print_step() { echo -e "${BLUE}[STEP]${NC} $1"; }

print_info "=========================================="
print_info "ReasonForge EKS Infrastructure Setup"
print_info "=========================================="
print_info "Cluster: ${EKS_CLUSTER_NAME}"
print_info "Region: ${REGION}"
echo ""

# Step 1: Get EKS OIDC Provider
print_step "Step 1: Getting EKS OIDC Provider..."
OIDC_ID=$(aws eks describe-cluster --name ${EKS_CLUSTER_NAME} --region ${REGION} \
  --query "cluster.identity.oidc.issuer" --output text | sed 's|https://||')

if [ -z "$OIDC_ID" ]; then
    print_error "Failed to get OIDC provider. Is the cluster running?"
    exit 1
fi

OIDC_PROVIDER_ARN="arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):oidc-provider/${OIDC_ID}"
print_info "OIDC Provider ARN: ${OIDC_PROVIDER_ARN}"
echo ""

# Step 2: Create/Update OIDC Provider if needed
print_step "Step 2: Checking OIDC Provider..."
if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn ${OIDC_PROVIDER_ARN} &>/dev/null; then
    print_warn "OIDC Provider not found. Creating..."
    eksctl utils associate-iam-oidc-provider \
      --cluster ${EKS_CLUSTER_NAME} \
      --region ${REGION} \
      --approve
    print_info "OIDC Provider created"
else
    print_info "OIDC Provider already exists"
fi
echo ""

# Get script directory to use absolute paths
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CLOUDFORMATION_DIR="${SCRIPT_DIR}/../cloudformation"

# Step 3: Deploy ECR Repository
print_step "Step 3: Deploying ECR Repository..."
aws cloudformation deploy \
  --template-file ${CLOUDFORMATION_DIR}/03-ecr-repository.yaml \
  --stack-name ${PROJECT_NAME}-ecr-${ENVIRONMENT} \
  --parameter-overrides \
    ProjectName=${PROJECT_NAME} \
    Environment=${ENVIRONMENT} \
  --region ${REGION} \
  --no-fail-on-empty-changeset

ECR_URI=$(aws cloudformation describe-stacks \
  --stack-name ${PROJECT_NAME}-ecr-${ENVIRONMENT} \
  --region ${REGION} \
  --query 'Stacks[0].Outputs[?OutputKey==`VLLMRepositoryUri`].OutputValue' \
  --output text)

print_info "ECR Repository: ${ECR_URI}"
echo ""

# Step 4: Deploy EKS IAM Roles (IRSA)
print_step "Step 4: Deploying EKS IAM Roles (IRSA)..."
aws cloudformation deploy \
  --template-file ${CLOUDFORMATION_DIR}/04-eks-iam-roles.yaml \
  --stack-name ${PROJECT_NAME}-eks-iam-${ENVIRONMENT} \
  --parameter-overrides \
    ProjectName=${PROJECT_NAME} \
    Environment=${ENVIRONMENT} \
    EKSClusterName=${EKS_CLUSTER_NAME} \
    EKSOIDCProviderArn=${OIDC_PROVIDER_ARN} \
    OIDCProviderUrl=${OIDC_ID} \
  --capabilities CAPABILITY_NAMED_IAM \
  --region ${REGION} \
  --no-fail-on-empty-changeset

VLLM_ROLE_ARN=$(aws cloudformation describe-stacks \
  --stack-name ${PROJECT_NAME}-eks-iam-${ENVIRONMENT} \
  --region ${REGION} \
  --query 'Stacks[0].Outputs[?OutputKey==`VLLMServiceAccountRoleArn`].OutputValue' \
  --output text)

ALB_ROLE_ARN=$(aws cloudformation describe-stacks \
  --stack-name ${PROJECT_NAME}-eks-iam-${ENVIRONMENT} \
  --region ${REGION} \
  --query 'Stacks[0].Outputs[?OutputKey==`ALBIngressControllerRoleArn`].OutputValue' \
  --output text)

print_info "vLLM Service Role ARN: ${VLLM_ROLE_ARN}"
print_info "ALB Controller Role ARN: ${ALB_ROLE_ARN}"
echo ""

# Step 5: Create Kubernetes Service Accounts
print_step "Step 5: Creating Kubernetes Service Accounts..."

# Create vLLM service account
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: ServiceAccount
metadata:
  name: vllm-service-account
  namespace: default
  annotations:
    eks.amazonaws.com/role-arn: ${VLLM_ROLE_ARN}
EOF

print_info "vLLM Service Account created"

# Create ALB controller service account
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: ServiceAccount
metadata:
  name: aws-load-balancer-controller
  namespace: kube-system
  annotations:
    eks.amazonaws.com/role-arn: ${ALB_ROLE_ARN}
EOF

print_info "ALB Controller Service Account created"
echo ""

# Step 6: Install AWS Load Balancer Controller
print_step "Step 6: Installing AWS Load Balancer Controller..."

# Add EKS chart repo
helm repo add eks https://aws.github.io/eks-charts 2>/dev/null || true
helm repo update

# Install/Upgrade ALB controller
helm upgrade --install aws-load-balancer-controller eks/aws-load-balancer-controller \
  -n kube-system \
  --set clusterName=${EKS_CLUSTER_NAME} \
  --set serviceAccount.create=false \
  --set serviceAccount.name=aws-load-balancer-controller \
  --set region=${REGION} \
  --set vpcId=$(aws eks describe-cluster --name ${EKS_CLUSTER_NAME} --region ${REGION} \
    --query "cluster.resourcesVpcConfig.vpcId" --output text)

print_info "Waiting for ALB Controller to be ready..."
kubectl wait --for=condition=ready pod \
  -l app.kubernetes.io/name=aws-load-balancer-controller \
  -n kube-system \
  --timeout=300s

print_info "ALB Controller is ready"
echo ""

# Step 7: Configure ECR credentials helper for nodes
print_step "Step 7: Verifying ECR access from nodes..."
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
print_info "ECR Registry: ${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
echo ""

# Summary
print_info "=========================================="
print_info "Infrastructure Setup Complete!"
print_info "=========================================="
echo ""
print_info "Resources Created:"
echo "  ✓ ECR Repository: ${ECR_URI}"
echo "  ✓ vLLM IAM Role: ${VLLM_ROLE_ARN}"
echo "  ✓ ALB Controller IAM Role: ${ALB_ROLE_ARN}"
echo "  ✓ Kubernetes Service Accounts created"
echo "  ✓ AWS Load Balancer Controller installed"
echo ""
print_info "Next Steps:"
echo "  1. Build and push vLLM container image to ECR"
echo "  2. Create Kubernetes deployment manifests"
echo "  3. Deploy vLLM service with LangSmith integration"
echo ""
print_info "See: ../serve/README.md for deployment instructions"
