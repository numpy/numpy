.. _devindex:

#####################
Contributing to NumPy
#####################

Not a coder? Not a problem! NumPy is multi-faceted, and we can use a lot of help.
These are all activities we'd like to get help with (they're all important, so
we list them in alphabetical order):

- Code maintenance and development
- Community coordination
- DevOps
- Developing educational content & narrative documentation
- Fundraising
- Marketing
- Project management
- Translating content
- Website design and development
- Writing technical documentation

We understand that everyone has a different level of experience,
also NumPy is a pretty well-established project, so it's hard to
make assumptions about an ideal "first-time-contributor". 
So, that's why we don't mark issues with the "good-first-issue"
label. Instead, you'll find `issues labeled "Sprintable" <https://github.com/numpy/numpy/labels/sprintable>`__.
These issues can either be:

- **Easily fixed** when you have guidance from an experienced
  contributor (perfect for working in a sprint).
- **A learning opportunity** for those ready to dive deeper,
  even if you're not in a sprint. 

Additionally, depending on your prior experience, some "Sprintable"
issues might be easy, while others could be more challenging for you.

Before you start working on an issue, check that it does not have the
``needs triage`` label, see :ref:`issue-triage`.

The rest of this document discusses working on the NumPy code base and documentation.
We're in the process of updating our descriptions of other activities and roles.
If you are interested in these other activities, please contact us!
You can do this via
the `numpy-discussion mailing list <https://mail.python.org/mailman/listinfo/numpy-discussion>`__,
or on `GitHub <https://github.com/numpy/numpy>`__ (open an issue or comment on a
relevant issue). These are our preferred communication channels (open source is open
by nature!), however if you prefer to discuss in a more private space first,
you can do so on Slack (see `numpy.org/contribute
<https://numpy.org/contribute/>`__ for details).

.. _issue-triage:

Issue triage
============

Every new issue automatically gets the ``needs triage`` label. The label means
that a maintainer still needs to review the issue and confirm it. Until the
label is removed, the issue is not ready to be worked on.

After you open an issue, it moves forward as follows:

1. A maintainer reviews the issue and may ask you for more information. An
   issue that cannot be confirmed may be closed, for example when it is a
   duplicate.
2. Once the issue is confirmed and it is clear how to proceed, the maintainer
   removes the ``needs triage`` label.
3. The issue is now ready to be worked on. We do not assign issues, so you do
   not need to ask first. Before you start, check that nobody has already
   opened a pull request for it.

If you would like to work on an issue that still has the ``needs triage``
label, please comment on the issue first and wait for a maintainer to respond.
This way you do not spend time on a change that may not be needed.

Issues that were opened before this label was introduced do not have it. For
those, check the discussion on the issue to see whether a maintainer has
confirmed it.

Issues found by automated analysis
----------------------------------

We highly discourage issues that were found by automated analysis, for example
with a fuzzer or an AI tool, and not through real-world use of NumPy. If you
still want to report such findings, please put them in a single issue.

The last question in the bug report template asks how the issue affects you.
Answer with a concrete example from real-world use of NumPy, not with general
reasons why the bug might be important.

.. _development-process-summary:

Development process - summary
=============================

Here's the short summary, complete TOC links are below:

1. If you are a first-time contributor:

   * Go to `https://github.com/numpy/numpy
     <https://github.com/numpy/numpy>`_ and click the
     "fork" button to create your own copy of the project.

   * Clone the project to your local computer::

      git clone --recurse-submodules https://github.com/your-username/numpy.git

   * Change the directory::

      cd numpy

   * Add the upstream repository::

      git remote add upstream https://github.com/numpy/numpy.git

   * Now, ``git remote -v`` will show two remote repositories named:

     - ``upstream``, which refers to the ``numpy`` repository
     - ``origin``, which refers to your personal fork

   * Pull the latest changes from upstream, including tags::

      git checkout main
      git pull upstream main --tags

   * Initialize numpy's submodules::

      git submodule update --init

2. Develop your contribution:

   * Create a branch for the feature you want to work on. Since the
     branch name will appear in the merge message, use a sensible name
     such as 'linspace-speedups'::

      git checkout -b linspace-speedups

   * Commit locally as you progress (``git add`` and ``git commit``)
     Use a :ref:`properly formatted<writing-the-commit-message>` commit message,
     write tests that fail before your change and pass afterward, run all the
     :ref:`tests locally<development-environment>`. Be sure to document any
     changed behavior in docstrings, keeping to the NumPy docstring
     :ref:`standard<howto-document>`.

3. To submit your contribution:

   * Push your changes back to your fork on GitHub::

      git push origin linspace-speedups

   * Go to GitHub. The new branch will show up with a green Pull Request
     button. Make sure the title and message are clear, concise, and self-
     explanatory. Then click the button to submit it.

   * Note that non-maintainers may only have two non-draft pull requests
     open for review at a time. See :ref:`pull-request-limit` for details
     and how to be allowed more open pull requests.

   * If your commit introduces a new feature or changes functionality, post on
     the `mailing list`_ to explain your changes. For bug fixes, documentation
     updates, etc., this is generally not necessary, though if you do not get
     any reaction, do feel free to ask for review.

4. Review process:

   * Reviewers (the other developers and interested community members) will
     write inline and/or general comments on your Pull Request (PR) to help
     you improve its implementation, documentation and style.  Every single
     developer working on the project has their code reviewed, and we've come
     to see it as friendly conversation from which we all learn and the
     overall code quality benefits.  Therefore, please don't let the review
     discourage you from contributing: its only aim is to improve the quality
     of project, not to criticize (we are, after all, very grateful for the
     time you're donating!). See our :ref:`Reviewer Guidelines
     <reviewer-guidelines>` for more information.

   * To update your PR, make your changes on your local repository, commit,
     **run tests, and only if they succeed** push to your fork. As soon as
     those changes are pushed up (to the same branch as before) the PR will
     update automatically. If you have no idea how to fix the test failures,
     you may push your changes anyway and ask for help in a PR comment.

   * Various continuous integration (CI) services are triggered after each PR
     update to build the code, run unit tests, measure code coverage and check
     coding style of your branch. The CI tests must pass before your PR can be
     merged. If CI fails, you can find out why by clicking on the "failed"
     icon (red cross) and inspecting the build and test log. To avoid overuse
     and waste of this resource,
     :ref:`test your work<recommended-development-setup>` locally before
     committing.

   * A PR must be **approved** by at least one core team member before merging.
     Approval means the core team member has carefully reviewed the changes,
     and the PR is ready for merging.

5. Document changes

   Beyond changes to a functions docstring and possible description in the
   general documentation, if your change introduces any user-facing
   modifications they may need to be mentioned in the release notes.
   To add your change to the release notes, you need to create a short file
   with a summary and place it in ``doc/release/upcoming_changes``.
   The file ``doc/release/upcoming_changes/README.rst`` details the format and
   filename conventions.

   If your change introduces a deprecation, make sure to discuss this first on
   GitHub or the mailing list first. If agreement on the deprecation is
   reached, follow :ref:`NEP 23 deprecation policy <NEP23>`  to add the deprecation.

6. Cross referencing issues

   If the PR relates to any issues, you can add the text ``xref gh-xxxx`` where
   ``xxxx`` is the number of the issue to github comments. Likewise, if the PR
   solves an issue, replace the ``xref`` with ``closes``, ``fixes`` or any of
   the other flavors `github accepts <https://help.github.com/en/articles/
   closing-issues-using-keywords>`_.

   In the source code, be sure to preface any issue or PR reference with
   ``gh-xxxx``.

For a more detailed discussion, read on and follow the links at the bottom of
this page.

.. _guidelines:

Guidelines
----------

* All code should have tests (see `test coverage`_ below for more details).
* All code should be `documented <https://numpydoc.readthedocs.io/
  en/latest/format.html#docstring-standard>`_.
* No changes are ever committed without review and approval by a core
  team member. Please ask politely on the PR or on the `mailing list`_ if you
  get no response to your pull request within a week.
* Do not include copyright notices in source code without explicitly discussing the need first. 
  In general, any code you contribute to the project is under the project `license <https://numpy.org/devdocs/license.html>`_.

.. _stylistic-guidelines:

Stylistic guidelines
--------------------

* Set up your editor to follow `PEP 8 <https://www.python.org/dev/peps/
  pep-0008/>`_ (remove trailing white space, no tabs, etc.).  Check code
  with ruff.

* Use NumPy data types instead of strings (``np.uint8`` instead of
  ``"uint8"``).

* Use the following import conventions::

   import numpy as np

* For C code, see :ref:`NEP 45 <NEP45>`.


Test coverage
-------------

Pull requests (PRs) that modify code should either have new tests, or modify existing
tests to fail before the PR and pass afterwards. You should :ref:`run the tests
<development-environment>` before pushing a PR.

Running NumPy's test suite locally requires some additional packages, such as
``pytest`` and ``hypothesis``. The additional testing dependencies are defined
in the ``test`` dependency group in ``pyproject.toml``, and can conveniently be
installed with::

    $ python -m pip install --group test

Tests for a module should ideally cover all code in that module,
i.e., statement coverage should be at 100%.

Coverage for the Python and the compiled C sources is collected by separate
tools, but both can be measured in a single ``spin test`` invocation.
First install the coverage tools along with NumPy's test requirements::

    $ python -m pip install coverage gcovr --group test

Then rebuild with C coverage instrumentation and run the tests, generating both
reports at once::

    $ spin build --clean --gcov
    $ spin test --coverage --gcov

The Python report is written to ``build/coverage`` and the C report to
``build/meson-logs/coveragereport``.

Python coverage
~~~~~~~~~~~~~~~

To measure the coverage of NumPy's Python sources, run::

  $ spin test --coverage

This will create a report in ``html`` format at ``build/coverage``, which can be
viewed with your browser, e.g.::

  $ firefox build/coverage/index.html

The report format is selected with ``pytest-cov``'s ``--cov-report`` option,
passed through after ``--``, which defaults to ``html``. It can be given more
than once, e.g. to additionally print a terminal summary and write an XML
report to a custom location::

  $ spin test --coverage -- --cov-report=term --cov-report=xml:$PWD/coverage.xml

See the `pytest-cov <https://pytest-cov.readthedocs.io/>`__ and `coverage.py
<https://coverage.readthedocs.io/>`__ documentation for the available report
formats and options.

C coverage
~~~~~~~~~~

Measuring the coverage of NumPy's compiled C sources with ``gcov`` requires a
build with coverage instrumentation, so rebuild first with::

  $ spin build --clean --gcov

Then run the tests with ``--gcov``::

  $ spin test --gcov

This runs the tests and writes the HTML report to
``build/meson-logs/coveragereport``.

The report format is selected with ``--gcov-format``, which defaults to
``html``::

  $ spin test --gcov --gcov-format=text

See the `gcovr <https://gcovr.com/>`__ documentation for the available formats.
Generating a C coverage report requires ``gcovr`` to be installed; ``spin``
reports if it is missing.

.. _building-docs:

Building docs
-------------

To build the HTML documentation, use::

  spin docs

You can also run ``make`` from the ``doc`` directory. ``make help`` lists
all targets.

To get the appropriate dependencies and other requirements,
see :ref:`howto-build-docs`.

Development process - details
=============================

The rest of the story

.. toctree::
   :maxdepth: 2

   ai_policy
   development_environment
   spin
   howto_build_docs
   development_workflow
   development_advanced_debugging
   development_ghcodespaces
   reviewer_guidelines
   ../benchmarking
   NumPy C style guide <https://numpy.org/neps/nep-0045-c_style_guide.html>
   depending_on_numpy
   releasing
   governance/index
   howto-docs

NumPy-specific workflow is in :ref:`numpy-development-workflow
<development-workflow>`.

.. _`mailing list`: https://mail.python.org/mailman/listinfo/numpy-discussion
