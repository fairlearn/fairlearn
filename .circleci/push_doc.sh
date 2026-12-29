#!/bin/bash
# This script is meant to be called in the "deploy" step defined in
# circle.yml. See https://circleci.com/docs/ for more details.
# The behavior of the script is controlled by environment variable defined
# in the circle.yml in the top level folder of the project.

set -ex

if [ -z $CIRCLE_PROJECT_USERNAME ];
then USERNAME="fairlearn-ci";
else USERNAME=$CIRCLE_PROJECT_USERNAME;
fi

DOC_REPO="fairlearn.github.io"
GENERATED_DOC_DIR=$1

if [[ -z "$GENERATED_DOC_DIR" ]]; then
    echo "Need to pass directory of the generated doc as argument"
    echo "Usage: $0 <generated_doc_dir>"
    exit 1
fi

# Absolute path needed because we use cd further down in this script
GENERATED_DOC_DIR=$(readlink -f $GENERATED_DOC_DIR)

# Save these paths before changing into the website repository.
if [ "$CIRCLE_BRANCH" = "main" ]
then
    STABLE_REDIRECT_SCRIPT=$(readlink -f scripts/generate_stable_redirects.py)
    VERSIONS_FILE=$(readlink -f docs/_static/versions.json)
fi

if [ "$CIRCLE_BRANCH" = "main" ]
then
    dir=main
else
    # Strip off 'release/' from the beginning and '.X' from the end
    dir="${CIRCLE_BRANCH:8:-2}"
fi

MSG="Pushing the docs to $dir/ for branch: $CIRCLE_BRANCH, commit $CIRCLE_SHA1"

cd $HOME
if [ ! -d $DOC_REPO ];
then git clone --depth 1 --no-checkout "git@github.com:fairlearn/"$DOC_REPO".git";
fi
cd $DOC_REPO

# check if it's a new branch

if [ "$CIRCLE_BRANCH" = "main" ]
then
    printf '%s\n' "$dir" stable > .git/info/sparse-checkout
else
    printf '%s\n' "$dir" > .git/info/sparse-checkout
fi
if ! git show HEAD:$dir >/dev/null
then
	# directory does not exist. Need to make it so sparse checkout works
	mkdir $dir
	touch $dir/index.html
	git add $dir
fi
git checkout main
git reset --hard origin/main
if [ -d $dir ]
then
	git rm -rf $dir/ && rm -rf $dir/
fi
cp -R $GENERATED_DOC_DIR $dir

# Update stable redirects only from main, after the release version list
# has been updated. Older release rebuilds must not change stable/.
if [ "$CIRCLE_BRANCH" = "main" ]
then
    python "$STABLE_REDIRECT_SCRIPT" "$PWD" "$VERSIONS_FILE"
fi
touch .nojekyll

# If we're working with main, we should also update the link from the
# landing page on fairlearn.org
if [ "$CIRCLE_BRANCH" = "main" ]
then
    echo "Copying all the newly generated files for the static landing page"
    ls $GENERATED_DOC_DIR/..
    # html
    cp $GENERATED_DOC_DIR/../static_landing_page/index.html .
    # js
    cp -r $GENERATED_DOC_DIR/../static_landing_page/js/ .
    # css
    cp -r $GENERATED_DOC_DIR/../static_landing_page/css/ .
    # fonts
    cp -r $GENERATED_DOC_DIR/../static_landing_page/fonts .
    # images
    cp -r $GENERATED_DOC_DIR/../static_landing_page/images .
fi

echo "fairlearn.org" > CNAME
git config user.email "ci-build@fairlearn.org"
git config user.name $USERNAME
git config push.default matching
git add -f $dir/
if [ "$CIRCLE_BRANCH" = "main" ]
then
    git add -f stable/
    git commit -m "$MSG" $dir stable
else
    git commit -m "$MSG" $dir
fi
if [ "$CIRCLE_BRANCH" = "main" ]
then
    # Commit every landing page file copied above, not only js/, so that
    # changes to the landing page go live without waiting for a release.
    git add -f index.html css/ fonts/ images/ js/
    # The landing page may not have changed, so use --allow-empty
    git commit --allow-empty -m "$MSG" index.html css fonts images js
fi
git push
echo $MSG
